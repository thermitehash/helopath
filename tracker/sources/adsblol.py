"""adsb.lol globe_history adapter.

Format notes (verified against a real release, see docs/format-notes.md):
- One release per UTC day, tag `vYYYY.MM.DD-planes-readsb-{prod,staging,mlatonly}-0`,
  split into parts `<tag>.tar.aa`, `.ab`, ... (sometimes a single `<tag>.tar`).
- There is one repo per year (globe_history_2025, globe_history_2026, ...). The change-over is not exact: the 2026 repo
  also holds days from mid-December 2025, so days near New Year are looked for in both.
- The repo's PREFERRED_RELEASES.txt has one line per day: comma-separated part URLs.
- Members: `./traces/<last 2 hex>/trace_full_<hex>.json`, lowercase hex, gzip bytes
  despite the .json name. Non-ICAO addresses are prefixed with `~` and are skipped.
"""
import gzip
import http.client
import json
import logging
import os
import re
import tarfile
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from typing import Iterator

from ..geo import BBox
from .. import rawstore
from .base import ScanStats, TracePoint, load_trace, parse_readsb_trace, trace_meta

log = logging.getLogger("tracker.ingest")

REPO = "adsblol/globe_history_{year}"
PREFERRED_URL = "https://raw.githubusercontent.com/{repo}/main/PREFERRED_RELEASES.txt"
DOWNLOAD_URL = "https://github.com/{repo}/releases/download/{tag}/{tag}.tar{suffix}"
MEMBER_RE = re.compile(r"/traces/[0-9a-f~]{2}/trace_full_(~?[0-9a-f]{6})\.json$")
TAG_RE = re.compile(r"/download/(v(\d{4})\.(\d{2})\.(\d{2})-planes-readsb-(\w+)-\d+)/")
USER_AGENT = "helopath-phase1 (+https://adsb.lol attribution: ODbL)"


def _open(url, offset=0):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if offset:
        req.add_header("Range", f"bytes={offset}-")
    return urllib.request.urlopen(req, timeout=120)


class ConcatStream:
    """Read several URLs (or local files) back to back as one stream, resuming an interrupted HTTP download with a Range
    request. A connection that closes early looks like the end of the file, so each part is also checked against its
    Content-Length: a part that cannot be read in full raises."""

    def __init__(self, parts, retries=5):
        self.parts = list(parts)
        self.retries = retries
        self.idx = -1
        self.cur = None
        self.offset = 0    # bytes read of the current part
        self.size = None   # its full size, when the server says
        self.total = 0

    def _next_part(self):
        self.idx += 1
        self.offset, self.size = 0, None
        if self.idx >= len(self.parts):
            self.cur = None
            return False
        p = self.parts[self.idx]
        if isinstance(p, Path) or not str(p).startswith("http"):
            self.cur = open(p, "rb")
        else:
            self.cur = _open(p)
            length = self.cur.headers.get("Content-Length")
            self.size = int(length) if length else None
        return True

    def _resume(self):
        self.cur = _open(self.parts[self.idx], self.offset)
        if self.offset and self.cur.status != 206:  # the whole file again: its bytes would be read twice
            raise OSError(f"server did not resume part {self.idx} at offset {self.offset}")

    def read(self, n=-1):
        n = n if n and n > 0 else 1 << 20
        attempt = 0
        while True:
            if self.cur is None and not self._next_part():
                return b""
            try:
                if attempt:
                    self._resume()
                b = self.cur.read(n)
                if not b and self.size is not None and self.offset < self.size:
                    raise ConnectionError(f"part {self.idx} ended at {self.offset:,} of {self.size:,} bytes")
            except (OSError, http.client.HTTPException) as e:
                attempt += 1
                if attempt > self.retries or not str(self.parts[self.idx]).startswith("http"):
                    raise
                log.warning("stream interrupted at part %d offset %d (%s); resuming", self.idx, self.offset, e)
                time.sleep(2**attempt)
                continue
            if b:
                self.offset += len(b)
                self.total += len(b)
                return b
            self.cur.close()
            self.cur = None


class StrictTarInfo(tarfile.TarInfo):
    """tarfile takes a damaged or missing header for the end of the archive, and stops without an error. Only the
    end-of-archive marker (a block of zeros, which every adsb.lol release has) is a real end."""

    @classmethod
    def fromtarfile(cls, tar):
        try:
            return super().fromtarfile(tar)
        except tarfile.EOFHeaderError:
            raise
        except tarfile.HeaderError as e:
            raise tarfile.ReadError(f"archive is incomplete or damaged: {e}") from e


def parse_preferred(text: str) -> dict[date, list[str]]:
    out = {}
    for line in text.splitlines():
        urls = [u.strip() for u in line.split(",") if u.strip()]
        if not urls:
            continue
        m = TAG_RE.search(urls[0])
        if m:
            out.setdefault(date(int(m[2]), int(m[3]), int(m[4])), urls)
    return out


def repos_for(day: date) -> list[str]:
    """The repos that can hold a day, most likely first: its own year's, then the next year's for December days (it
    opens early) or the previous year's for January days (in case the new one opens late)."""
    years = [day.year] + ([day.year + 1] if day.month == 12 else [day.year - 1] if day.month == 1 else [])
    return [REPO.format(year=y) for y in years]


def release_size(day: date, tag: str):
    """Total bytes of a release's parts as published now, or None if the release is no longer there."""
    for repo in repos_for(day):
        for suffixes in ([f".a{c}" for c in "abcdefghij"], [""]):  # split parts, or a single .tar
            total = 0
            for suffix in suffixes:
                try:
                    with _open(DOWNLOAD_URL.format(repo=repo, tag=tag, suffix=suffix)) as r:
                        total += int(r.headers["Content-Length"])
                except urllib.error.HTTPError as e:
                    if e.code != 404:
                        raise
                    break
            if total:
                return total
    return None


class AdsbLolAdapter:
    name = "adsblol"

    def __init__(self, local_parts=None):
        self.local_parts = local_parts  # for tests and manual runs: list of local part files
        self.stats = ScanStats()

    # --- release resolution -------------------------------------------------
    def resolve_parts(self, day: date) -> tuple[str, list]:
        if self.local_parts:
            return "local:" + ",".join(os.path.basename(str(p)) for p in self.local_parts), list(self.local_parts)
        repos = repos_for(day)
        for repo in repos:
            try:
                with _open(PREFERRED_URL.format(repo=repo)) as r:
                    preferred = parse_preferred(r.read().decode())
            except urllib.error.URLError as e:
                log.warning("could not read PREFERRED_RELEASES.txt of %s: %s", repo, e)
                continue
            if day in preferred:
                urls = preferred[day]
                if TAG_RE.search(urls[0])[5] == "mlatonly":  # no ADS-B positions: far from the whole day
                    log.warning("%s: %s only lists an MLAT-only release; looking elsewhere", day, repo)
                    continue
                return TAG_RE.search(urls[0])[1], urls
        # Fallback: probe prod, then staging, for split parts.
        for repo in repos:
            for kind in ("prod", "staging"):
                tag = f"v{day:%Y.%m.%d}-planes-readsb-{kind}-0"
                urls = []
                for suffix in (f".a{c}" for c in "abcdefghij"):
                    url = DOWNLOAD_URL.format(repo=repo, tag=tag, suffix=suffix)
                    try:
                        _open(url).close()
                    except urllib.error.HTTPError as e:
                        if e.code != 404:  # a server error is not the end of the list of parts
                            raise
                        break
                    urls.append(url)
                if urls:
                    return tag, urls
        raise FileNotFoundError(f"no full adsb.lol release found for {day} in {' or '.join(repos)}")

    # --- scanning --------------------------------------------------------------
    def scan_day(self, day: date, candidates: set[str], bbox: BBox) -> Iterator[str]:
        """Stream the day's archive; retain and yield in-bbox traces of candidate hexes."""
        self.stats = st = ScanStats()
        st.release_used, parts = self.resolve_parts(day)
        stream = ConcatStream(parts)
        with tarfile.open(fileobj=stream, mode="r|", tarinfo=StrictTarInfo) as tar:
            for member in tar:
                st.members_scanned += 1
                if st.members_scanned % 5000 == 0:
                    tar.members = []  # stream mode keeps every TarInfo otherwise
                    st.bytes_streamed = stream.total
                m = MEMBER_RE.search(member.name)
                if not m or not member.isfile():
                    continue
                hexid = m[1]
                if hexid not in candidates:  # skipped members are read past, not decompressed
                    continue
                raw = tar.extractfile(member).read()
                doc = json.loads(gzip.decompress(raw))
                if not any(bbox.contains(p[1], p[2]) for p in doc.get("trace", ()) if p[1] is not None):
                    continue
                rawstore.put(self.name, day, hexid, raw)
                st.candidates_kept += 1
                st.bytes_retained += len(raw)
                st.kept_hexes.append(hexid)
                yield hexid
        st.bytes_streamed = stream.total

    def parse(self, data: bytes) -> Iterator[TracePoint]:
        return parse_readsb_trace(load_trace(data), self.name)

    def meta(self, data: bytes) -> dict:
        return trace_meta(data)
