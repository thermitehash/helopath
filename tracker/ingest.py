"""Nightly ingest orchestration (spec section 6)."""
import logging
import time
from datetime import date, timedelta

from django.conf import settings
from django.utils import timezone

from .geo import BBox
from .inference import pipeline
from .models import IngestRun, RebuildRequest
from .registry import candidate_hexes
from .sources import get_adapter

log = logging.getLogger("tracker.ingest")


def ingest_day(day: date, source="adsblol", adapter=None, infer=True):
    adapter = adapter or get_adapter(source)
    run = IngestRun.objects.create(day=day, source=source, status=IngestRun.RUNNING)
    t0 = time.monotonic()
    try:
        candidates = candidate_hexes()
        if not candidates:
            raise RuntimeError("candidate pool is empty: run `manage.py load_registry` first")
        for _ in adapter.scan_day(day, candidates, BBox.from_settings()):
            pass
        st = adapter.stats
        run.release_used = st.release_used
        run.members_scanned = st.members_scanned
        run.candidates_kept = st.candidates_kept
        run.bytes_streamed = st.bytes_streamed
        run.bytes_retained = st.bytes_retained
        if infer:
            pipeline.build_legs(source, set(st.kept_hexes))
            if source == settings.PRIMARY_SOURCE:
                pipeline.build_downstream(source)
        run.status = IngestRun.OK
        if source == settings.PRIMARY_SOURCE:
            run.size_check = IngestRun.COMPLETE  # the adapter raises unless it reads the whole archive
    except Exception as e:  # recorded, then re-raised so the timer unit shows failure
        run.status = IngestRun.FAILED
        run.error = f"{type(e).__name__}: {e}"
        log.exception("ingest %s %s failed", source, day)
        raise
    finally:
        run.duration_s = round(time.monotonic() - t0, 1)
        if run.status == IngestRun.FAILED and adapter.stats:
            run.members_scanned = adapter.stats.members_scanned
            run.bytes_streamed = adapter.stats.bytes_streamed
        run.save()
    return run


def day_done(day, source):
    return IngestRun.objects.filter(day=day, source=source, status=IngestRun.OK).exists()


RECENT_DAYS = 3  # the nightly always tries these; a failure there is retried within hours


def missing_days(source, today=None):
    """Days with no successful ingest, oldest first: from the first day ever ingested (or BACKFILL_DAYS ago, if later) to
    the day before yesterday (yesterday's release may not be out yet)."""
    today = today or utc_today()
    ok = set(IngestRun.objects.filter(source=source, status=IngestRun.OK).values_list("day", flat=True))
    if not ok:
        return []
    # A day found to be partly saved counts as ingested before: it must not drop out for being the oldest.
    short = IngestRun.objects.filter(source=source, size_check=IngestRun.SHORT).values_list("day", flat=True)
    first = max(min(ok.union(short)), today - timedelta(days=settings.BACKFILL_DAYS))
    days = (first + timedelta(days=i) for i in range((today - first).days - 1))
    return [d for d in days if d not in ok]


def catch_up_days(source, today):
    """Missed days older than RECENT_DAYS that are due another try tonight, oldest first, at most
    NIGHTLY_CATCH_UP_DAYS. A day that keeps failing is tried again 1, 2, 4 and then every 7 days after its last
    failure, so one with no release upstream does not take up every night."""
    failed = {}
    for day, at in IngestRun.objects.filter(source=source, status=IngestRun.FAILED).values_list("day", "started_at"):
        failed.setdefault(day, set()).add(at.astimezone(timezone.get_fixed_timezone(0)).date())
    due = []
    for day in missing_days(source, today):
        tries = failed.get(day)
        wait = min(2 ** (len(tries) - 1), 7) if tries else 0
        if day < today - timedelta(days=RECENT_DAYS) and (not tries or max(tries) + timedelta(days=wait) <= today):
            due.append(day)
    return due[:settings.NIGHTLY_CATCH_UP_DAYS]


def process_rebuild_requests(progress=None):
    from .rebuilds import run_full

    pending = RebuildRequest.objects.filter(processed_at__isnull=True)
    sources = set(pending.values_list("source", flat=True))
    for source in sources:
        try:
            run_full(source, "requested by an admin", progress=progress)
        finally:  # done, or failed and waiting for its own retry (rebuilds.schedule_retry)
            RebuildRequest.objects.filter(processed_at__isnull=True, source=source).update(processed_at=timezone.now())
    return sources


def utc_today():
    return timezone.now().astimezone(timezone.get_fixed_timezone(0)).date()


def run_backfill(days, source="adsblol", log=print):
    """Ingest the last `days` UTC days, skipping finished ones (resumable), then rebuild once."""
    today = utc_today()
    failures = 0
    for back in range(days, 0, -1):
        day = today - timedelta(days=back)
        done = days - back
        if day_done(day, source):
            continue
        log(f"[{done}/{days}] {day}: scanning…")
        try:
            # Inference runs once at the end; per day it would rebuild missions `days` times.
            run = ingest_day(day, source, infer=False)
            log(f"[{done + 1}/{days}] {day}: kept {run.candidates_kept} aircraft in {run.duration_s:.0f} s")
        except Exception as e:
            failures += 1
            log(f"[{done + 1}/{days}] {day}: FAILED {e}")
    log("rebuilding derived tables from retained traces…")
    from .rebuilds import run_full
    log(str(run_full(source, "backfill", progress=log)))
    if failures:
        raise RuntimeError(f"{failures} day(s) failed; press Backfill again to retry them")


def run_nightly(source="adsblol", log=print):
    """Ingest any of the last RECENT_DAYS UTC days not yet done, then older missed days (catch_up_days), process queued
    rebuilds, purge. True if the recent days all went well; an older day that fails again is shown on the Operations
    page and has its own, slower retries."""
    today = utc_today()
    ok = True
    older = catch_up_days(source, today)
    for back in range(RECENT_DAYS, 0, -1):  # releases appear the following day; catch up on a missed night
        day = today - timedelta(days=back)
        if day_done(day, source):
            continue
        try:
            run = ingest_day(day, source)
            log(f"{day}: kept {run.candidates_kept} in {run.duration_s:.0f} s")
        except Exception as e:
            ok = False
            log(f"{day}: FAILED {e}")
    for day in older:
        try:
            run = ingest_day(day, source)
            log(f"{day} (missed earlier): kept {run.candidates_kept} in {run.duration_s:.0f} s")
        except Exception as e:
            log(f"{day} (missed earlier): FAILED {e}")
    rebuilt = process_rebuild_requests()
    if rebuilt:
        log(f"rebuilt: {', '.join(sorted(rebuilt))}")
    log(f"purged {pipeline.purge_undiscovered(source, today)} undiscovered traces past retention")
    return ok
