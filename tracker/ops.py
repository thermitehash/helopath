"""Run chores queued from the Operations page. Called by the background worker."""
import io
import resource
import tempfile
import traceback
from pathlib import Path

from django.conf import settings
from django.utils import timezone

from .inference import pipeline
from .ingest import run_backfill, utc_today
from .models import IngestRun, OpsTask, WorkerState
from .nasr import download_apt_base, extract_apt_base
from .registry import download_registry, load_registry
from .rules import apply_auto_confirm_rules
from .seed import seed_sites


def memory_note():
    """This process's memory, for the worker's log: it runs in a small container, and one that is stopped for using too
    much leaves no error behind."""
    try:
        now = int(Path("/proc/self/statm").read_text().split()[1]) * resource.getpagesize() // 2**20
    except (OSError, ValueError, IndexError):  # not Linux
        return ""
    return f" [memory {now} MB, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB]"


def _logger(task, echo=None):
    def log(line):
        if echo:
            echo(f"task {task.pk} {task.kind}: {line}{memory_note()}")
        task.log += f"{timezone.now():%H:%M:%S} {line}\n"
        task.save(update_fields=["log"])
        WorkerState.objects.filter(pk=1).update(heartbeat=timezone.now(), current=f"{task.get_kind_display()}: {line}"[:200])
    return log


def run_task(task: OpsTask, echo=None):
    """Run one task. Its log is kept with the task; `echo` also gets each line (the worker's own log)."""
    log = _logger(task, echo)
    task.status, task.started_at = OpsTask.RUNNING, timezone.now()
    task.save(update_fields=["status", "started_at"])
    try:
        if task.kind == OpsTask.LOAD_REGISTRY:
            path = Path(tempfile.mkdtemp()) / "ReleasableAircraft.zip"
            log("downloading FAA registry (about 60 MB)…")
            download_registry(path)
            log(f"loaded {load_registry(path)} rotorcraft with Mode S codes")
        elif task.kind == OpsTask.SEED_SITES:
            if task.upload:
                log("using uploaded file")
                csv_bytes = extract_apt_base(bytes(task.upload))
            else:
                csv_bytes = download_apt_base(utc_today(), log=log)
            created, updated, skipped = seed_sites(io.BytesIO(csv_bytes))
            log(f"sites created {created}, updated {updated}, skipped {skipped} (already reviewed)")
            if created or updated:
                from .rebuild_flag import flag_full
                flag_full("FAA sites seeded")
                log("full rebuild scheduled for tonight to apply them")
        elif task.kind == OpsTask.BACKFILL:
            run_backfill(settings.BACKFILL_DAYS, log=log)
        elif task.kind == OpsTask.REBUILD:
            from .rebuilds import run_full
            log(str(run_full(settings.PRIMARY_SOURCE, "requested from Operations", progress=log)))
        elif task.kind == OpsTask.REFRESH:
            src = settings.PRIMARY_SOURCE
            log(f"auto-confirmed {apply_auto_confirm_rules()} aircraft by rule")
            from .faa import merge_duplicate_faa_sites
            for keep, names in merge_duplicate_faa_sites():
                log(f"merged into {keep.name} (FAA {keep.faa_id}): {', '.join(names)}")
            from .resolution import auto_expand_radii
            for site, old, new, n in auto_expand_radii(src):
                log(f"widened {site.name}: {old} m -> {new} m ({n} landings just outside)")
            log(f"clusters {pipeline.build_clusters(src)}, missions {pipeline.build_missions(src)}, "
                f"aggregates {pipeline.build_aggregates(src)}, coverage cells {pipeline.build_coverage(src)}")
        task.status = OpsTask.OK
        log("done")
    except Exception as e:
        task.status = OpsTask.FAILED
        log(f"FAILED: {e}")
        task.log += traceback.format_exc()[-3000:]
    task.finished_at = timezone.now()
    task.upload = None  # don't keep uploaded files around
    task.save(update_fields=["status", "finished_at", "log", "upload"])
    WorkerState.objects.filter(pk=1).update(current="")
    return task.status


def queue_refresh(user=None):
    """Queue one refresh after review decisions; several quick decisions share one queued task."""
    if not OpsTask.objects.filter(kind=OpsTask.REFRESH, status=OpsTask.QUEUED).exists():
        OpsTask.objects.create(kind=OpsTask.REFRESH, requested_by=user)


NO_PROGRESS = "worker restarted during this task, with no new day finished"


def _resume_or_give_up(task):
    """A backfill cut short by a restart is resumed, unless it has now been cut short BACKFILL_MAX_STOPS times without
    finishing a day in between: then it is probably what stops the worker, and as queued tasks run first it would keep
    the nightly from ever running. Returns whether it was resumed."""
    progressed = IngestRun.objects.filter(source=settings.PRIMARY_SOURCE, status=IngestRun.OK,
                                          started_at__gte=task.started_at or task.requested_at).exists()
    task.log += f"{timezone.now():%H:%M:%S} {'worker restarted during this task' if progressed else NO_PROGRESS}\n"
    stops = 0
    for line in reversed(task.log.splitlines()):  # how many times in a row
        if line.endswith(NO_PROGRESS):
            stops += 1
        elif line.endswith("worker restarted during this task"):
            break
    if stops < settings.BACKFILL_MAX_STOPS:
        task.status = OpsTask.QUEUED
    else:
        task.status, task.finished_at = OpsTask.FAILED, timezone.now()
        task.log += (f"{timezone.now():%H:%M:%S} FAILED: stopped the worker {stops} times in a row. Missing days are left to "
                     "the nightly, and the rebuild to its own retries.\n")
    task.save(update_fields=["log", "status", "finished_at"])
    return task.status == OpsTask.QUEUED


def recover_interrupted():
    """After a worker restart: resume an interrupted backfill (it is resumable, and ends with a full rebuild) unless it
    keeps stopping the worker, run an interrupted full rebuild again (see rebuilds.schedule_retry), and fail anything
    else. Interrupted recounts and partial rebuilds are still pending, so they run again on their own."""
    from .models import PendingRebuild, RebuildRequest, RebuildRun
    from .rebuilds import schedule_retry
    WorkerState.get()
    WorkerState.objects.filter(pk=1).update(current="")
    resumed = False
    for task in OpsTask.objects.filter(status=OpsTask.RUNNING):
        if task.kind == OpsTask.BACKFILL:
            resumed |= _resume_or_give_up(task)
            continue
        task.log += f"{timezone.now():%H:%M:%S} worker restarted during this task\n"
        task.status = OpsTask.FAILED
        task.save(update_fields=["log", "status"])
    unfinished = RebuildRun.objects.filter(finished_at__isnull=True)
    if unfinished.filter(kind=PendingRebuild.FULL).exists() and not resumed:
        # The request behind it is replaced by the retry, so a rebuild that keeps stopping the worker backs off.
        RebuildRequest.objects.filter(processed_at__isnull=True, source=settings.PRIMARY_SOURCE).update(
            processed_at=timezone.now())
        schedule_retry("the last full rebuild was interrupted by a restart", interrupted=True)
    unfinished.update(finished_at=timezone.now(), ok=False)
