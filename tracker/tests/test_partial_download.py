"""A download that stops early must be resumed or fail: never saved as a complete day."""
import http.server
import io
import threading
import urllib.error
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from django.test import SimpleTestCase, TestCase

from tracker.geo import BBox
from tracker.ingest import day_done, ingest_day
from tracker.models import IngestRun, RegistryAircraft
from tracker.sources.adsblol import AdsbLolAdapter

from . import synth

DAY = date(2026, 10, 6)
N = 60
HEXES = {f"a{i:05x}" for i in range(N)}


class PartialDownloadTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        points, _ = synth.flight([(40.0, -89.0), (40.3, -89.2)], 3600)
        cls.parts = synth.split(synth.build_tar([synth.trace_doc(h, DAY, points) for h in sorted(HEXES)]), 2)

    def setUp(self):
        for target in ("time.sleep", "log.warning"):
            patcher = mock.patch(f"tracker.sources.adsblol.{target}")
            patcher.start()
            self.addCleanup(patcher.stop)

    def _serve(self, cut_part, cut, resumes=True, ranges=True):
        """URLs of the two parts; `cut_part` closes the connection after `cut` bytes. With resumes=False every later
        request for it closes at once; with ranges=False the server ignores Range."""
        parts = self.parts
        self.requests = requests = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                i, start = int(self.path[1:]), 0
                asked = self.headers.get("Range")
                requests.append((i, asked))
                if asked and ranges:
                    start = int(asked.split("=")[1].rstrip("-"))
                body = parts[i][start:]
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if i == cut_part and not asked:
                    body = body[:cut]
                elif i == cut_part and not resumes:
                    body = b""
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return [f"http://127.0.0.1:{server.server_port}/{i}" for i in range(2)]

    def _scan(self, urls):
        adapter = AdsbLolAdapter()
        with mock.patch.object(adapter, "resolve_parts", return_value=("test", urls)):
            return set(adapter.scan_day(DAY, HEXES, BBox.from_settings()))

    def test_early_close_is_resumed_wherever_it_happens(self):
        for part in (0, 1):
            for share in (0.1, 0.37, 0.5, 0.61, 0.7):  # beyond that, part 1 is only padding
                with self.subTest(part=part, share=share):
                    cut = int(len(self.parts[part]) * share)
                    self.assertEqual(self._scan(self._serve(part, cut)), HEXES)
                    self.assertIn((part, f"bytes={cut}-"), self.requests)

    def test_a_part_that_never_completes_fails_the_day(self):
        RegistryAircraft.objects.bulk_create(RegistryAircraft(
            n_number=h[:6], mode_s_hex=h, type_aircraft="6", loaded_at="2026-10-01T00:00Z") for h in HEXES)
        adapter = AdsbLolAdapter()
        for share in (0.3, 0.61, 0.9):
            urls = self._serve(0, int(len(self.parts[0]) * share), resumes=False)
            with mock.patch.object(adapter, "resolve_parts", return_value=("test", urls)), \
                    mock.patch("tracker.ingest.log.exception"), self.assertRaisesMessage(ConnectionError, "ended at"):
                ingest_day(DAY, adapter=adapter)
        self.assertFalse(day_done(DAY, "adsblol"))
        self.assertEqual(set(IngestRun.objects.values_list("status", flat=True)), {IngestRun.FAILED})

    def test_a_server_that_cannot_resume_fails_rather_than_repeating_bytes(self):
        with self.assertRaisesMessage(OSError, "did not resume"):
            self._scan(self._serve(0, len(self.parts[0]) // 2, ranges=False))

    def test_a_damaged_or_missing_piece_is_not_the_end_of_the_archive(self):
        data = b"".join(self.parts)
        cases = {"no end marker": data.rstrip(b"\0"), "second part missing": self.parts[0],
                 "bytes missing": data[: len(data) // 3] + data[len(data) // 3 + 700:]}
        # Cut exactly between two members, so nothing but the missing marker shows it.
        end = data.index(b"./traces/", len(data) // 2)
        cases["cut between members"] = data[:end]
        with TemporaryDirectory() as tmp:
            for name, blob in cases.items():
                path = Path(tmp) / "part"
                path.write_bytes(blob)
                with self.subTest(name), self.assertRaises(Exception):
                    list(AdsbLolAdapter(local_parts=[path]).scan_day(DAY, HEXES, BBox.from_settings()))


class ReleaseChoiceTests(SimpleTestCase):
    def _open(self, listed, probes):
        def fake(url, offset=0):
            if url.endswith("PREFERRED_RELEASES.txt"):
                return io.BytesIO(listed.encode())
            code = next((c for end, c in probes.items() if url.endswith(end)), 404)
            if code == 200:
                return io.BytesIO(b"")
            raise urllib.error.HTTPError(url, code, "x", {}, io.BytesIO())
        return mock.patch("tracker.sources.adsblol._open", fake)

    def test_mlat_only_release_is_not_a_full_day(self):
        tag = "v2026.10.06-planes-readsb-mlatonly-0"
        listed = f"https://github.com/adsblol/globe_history_2026/releases/download/{tag}/{tag}.tar"
        with self.assertLogs("tracker.ingest"), self._open(listed, {}), self.assertRaises(FileNotFoundError):
            AdsbLolAdapter().resolve_parts(DAY)
        with self.assertLogs("tracker.ingest"), self._open(listed, {"prod-0.tar.aa": 200}):
            self.assertIn("prod-0", AdsbLolAdapter().resolve_parts(DAY)[0])

    def test_server_error_while_listing_parts_is_not_the_last_part(self):
        with self._open("", {"prod-0.tar.aa": 200, "prod-0.tar.ab": 503}), \
                self.assertRaises(urllib.error.HTTPError):
            AdsbLolAdapter().resolve_parts(DAY)
