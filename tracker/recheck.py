"""Find days that were saved from a partial download, and import them again.

Imports once took a connection that closed early for the end of the archive, and recorded the day as OK. Each such run
says how many bytes it read, so comparing that with the release's published size shows which days were cut short. Run by
the worker in its spare time, a few days at a time; every run is checked once. A short run is marked failed, which makes
its day a missing day, and a backfill is queued to import it. What it did save stays until then."""

from datetime import timedelta

from django.conf import settings
from django.utils import timezone

from .models import IngestRun, OpsTask
from .sources.adsblol import release_size

RUNS_PER_TICK = 5
# A full read can stop at the first of the archive's two 512-byte end blocks, so it may leave this much unread.
END_BLOCKS = 1024
RETRY_AFTER = timedelta(hours=1)
_retry = {"at": None}  # after a network error (this worker process)


def unchecked_runs(today=None):
    """Successful runs of the last BACKFILL_DAYS (what a backfill can import again) whose size was never checked."""
    today = today or timezone.now().astimezone(timezone.get_fixed_timezone(0)).date()
    return IngestRun.objects.filter(source=settings.PRIMARY_SOURCE, status=IngestRun.OK, size_check="",
                                    day__gte=today - timedelta(days=settings.BACKFILL_DAYS)).order_by("day", "pk")


def check_run(run):
    """Compare one run with its release. Returns a line for the log. Raises on network errors (nothing is changed)."""
    if "-mlatonly-" in run.release_used:
        problem = "Recheck: imported from an MLAT-only release, which has no ADS-B positions"
    else:
        size = release_size(run.day, run.release_used)
        if size is None:
            run.size_check = IngestRun.UNKNOWN
            run.save(update_fields=["size_check"])
            return f"recheck {run.day}: cannot check, release {run.release_used or '(not recorded)'} not found"
        missing = size - run.bytes_streamed
        if 0 <= missing <= END_BLOCKS:
            run.size_check = IngestRun.COMPLETE
            run.save(update_fields=["size_check"])
            return f"recheck {run.day}: complete"
        problem = f"Recheck: read {run.bytes_streamed:,} of {size:,} bytes"
    run.size_check, run.status, run.error = IngestRun.SHORT, IngestRun.FAILED, problem
    run.save(update_fields=["size_check", "status", "error"])
    return f"recheck {run.day}: SHORT. {problem}"


def _queue_reimport(log):
    """Once everything is checked: queue a backfill if a short day has no good import yet."""
    good = IngestRun.objects.filter(source=settings.PRIMARY_SOURCE, status=IngestRun.OK).values("day")
    short = (IngestRun.objects.filter(source=settings.PRIMARY_SOURCE, size_check=IngestRun.SHORT)
             .exclude(day__in=good).values("day").distinct().count())
    if short and not OpsTask.objects.filter(kind=OpsTask.BACKFILL, status__in=[OpsTask.QUEUED, OpsTask.RUNNING]).exists():
        OpsTask.objects.create(kind=OpsTask.BACKFILL, log=f"Queued by the recheck: {short} day(s) were partly saved\n")
        log(f"recheck: queued a backfill for {short} partly saved day(s)")


def recheck_saved_days(now=None, log=print):
    """Check the next few runs. Returns what it did, or None if there was nothing to do (or it is waiting after a
    network error)."""
    now = now or timezone.now()
    if _retry["at"] and now < _retry["at"]:
        return None
    runs = list(unchecked_runs()[:RUNS_PER_TICK])
    if not runs:
        return None
    for run in runs:
        try:
            log(check_run(run))
        except Exception as e:  # try again later; the day stays as it is and is still listed as unchecked
            _retry["at"] = now + RETRY_AFTER
            log(f"recheck {run.day}: could not read the release size ({type(e).__name__}: {e}); trying again in 1 h")
            return None
    left = unchecked_runs().count()
    if not left:
        _queue_reimport(log)
    return f"recheck: {len(runs)} checked, {left} left"
