"""Read-only preview of three proposed accuracy fixes, on the production data. Temporary: it is removed when the fixes
are decided. Runs once after each worker start, in its spare time, and writes the figures before and after each fix to
the worker's log. Nothing is saved: trial missions are built inside a transaction that is always rolled back."""

import re
from collections import Counter
from datetime import datetime, time, timedelta

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from .geo import haversine_m
from .models import Aircraft, IngestRun, Leg, Mission, Site

_done = {"steps": 0}


class _RollBack(Exception):
    pass


def usual(log):
    """"Vs usual" on the daily card: average over days that have data, not over 28 days."""
    from .daily import BASELINE_DAYS, _window, summary_day
    from .periods import flights_q
    source = settings.PRIMARY_SOURCE
    ok = set(IngestRun.objects.filter(source=source, status=IngestRun.OK).values_list("day", flat=True))
    covered = lambda d: d in ok and d + timedelta(days=1) in ok  # noqa: E731
    day, _ = summary_day(source)
    if day is None:
        return log("preview 6: no full day of data")
    start, end = _window(day)
    base_days = [day - timedelta(days=i) for i in range(1, BASELINE_DAYS + 1)]
    n = sum(map(covered, base_days))
    for name, model in (("missions", Mission), ("legs", Leg)):
        qs = model.objects.filter(flights_q((Aircraft.CONFIRMED,)), source=source)
        value = qs.filter(start_ts__gte=start, start_ts__lt=end).count()
        total = qs.filter(start_ts__gte=_window(base_days[-1])[0], start_ts__lt=start).count()
        log(f"preview 6: {day} {name} {value}; usual {total / BASELINE_DAYS:.1f} before, "
            f"{total / n if n else 0:.1f} after ({n} of {BASELINE_DAYS} days have data)")
    first = min(ok)
    days = [first + timedelta(days=i) for i in range((day - first).days + 1)]
    short = [d for d in days if covered(d) and not all(covered(d - timedelta(days=i)) for i in range(1, BASELINE_DAYS + 1))]
    log(f"preview 6: of {len(days)} days since {first}, {len(short)} have a 28-day average with missing days in it")


def radii(log):
    """Automatic radius widening: count only observed landings, not lost signals."""
    from .resolution import auto_radius_ok, diagnose, radius_suggestions
    source = settings.PRIMARY_SOURCE
    legs = Leg.objects.filter(source=source, aircraft__status__in=Aircraft.VISIBLE,
                              start_ts__gte=timezone.now() - timedelta(days=90))
    d = diagnose(legs, source)
    landed = Counter(r.nearest_site.pk for r in d.rows if r.category == "near_site" and r.end_state == Leg.LANDED)
    log(f"preview 5: {d.counts['near_site']} legs end just outside a site now: {sum(landed.values())} landings, "
        f"{d.counts['near_site'] - sum(landed.values())} lost signals")
    now = [s for s, n, new, near in radius_suggestions(d, limit=None) if auto_radius_ok(s, new, near)]
    log(f"preview 5: sites due to widen now: {len(now)} before; "
        f"{sum(landed[s.pk] >= 2 for s in now)} of them have 2 or more landings")
    ring_total, weak = Counter(), []
    sites = list(Site.objects.filter(is_active=True, notes__contains="Radius widened automatically from"))
    for site in sites:
        old = int(re.search(r"widened automatically from (\d+) m", site.notes)[1])
        ring = Counter(state for state, lat, lon in Leg.objects.filter(source=source, end_site=site).values_list(
            "end_state", "end_lat", "end_lon") if haversine_m(site.lat, site.lon, lat, lon) > old)
        ring_total.update(ring)
        if ring[Leg.LANDED] < 2:
            weak.append((site, old, ring))
    log(f"preview 5: {len(sites)} active sites were widened automatically ({sum(s.reviewed for s in sites)} reviewed); legs "
        f"in the added rings: {dict(ring_total)}; {len(weak)} sites have fewer than 2 landings there")
    for site, old, ring in weak[:25]:
        log(f"preview 5:   {site.name}: {old} -> {site.radius_m} m, {dict(ring)}")


def moves(log):
    """Inferred base: a base for each stay, instead of one for all time."""
    from .inference import pipeline
    from .inference.bases import base_stays
    from .periods import Span, spans_by_aircraft
    source = settings.PRIMARY_SOURCE
    planes = Aircraft.objects.filter(status__in=Aircraft.VISIBLE, base__isnull=True).select_related("inferred_base")
    before, after, moved, same = Counter(), Counter(), 0, 0
    volumes = pipeline.HospitalVolumes(source, spans_by_aircraft())
    for a in planes:
        stays = base_stays(a, source)
        if len(stays) < 2:
            same += 1
            continue
        moved += 1
        sites = Site.objects.in_bulk([s.ref for s in stays if s.kind == "site"])
        old = new = Counter()
        try:
            with transaction.atomic():
                q = Mission.objects.filter(source=source, aircraft=a)
                if a.active_from:
                    q = q.filter(start_ts__gte=datetime.combine(a.active_from, time.min, tzinfo=pipeline.local_tz()))
                old = Counter(q.values_list("label", flat=True))
                q.delete()
                legs = list(Leg.objects.filter(source=source, aircraft=a).select_related("end_site", "start_site")
                            .defer("simplified_track"))
                for k, s in enumerate(stays):
                    site = sites.get(s.ref) if s.kind == "site" else None
                    span = Span(a.active_from if k == 0 else s.start,
                                stays[k + 1].start - timedelta(days=1) if k + 1 < len(stays)
                                else (a.active_to if a.retired else None),
                                site, site.lat if site else s.lat, site.lon if site else s.lon, True,
                                a.operator_id, a.program_id, a.call_sign)
                    mine = [leg for leg in legs if span.contains(pipeline.local_day(leg.start_ts))]
                    if mine:
                        pipeline._build_period_missions(source, a, span, mine, volumes,
                                                        timedelta(hours=settings.MISSION_MAX_LEG_GAP_HOURS))
                new = Counter(q.all().values_list("label", flat=True))
                raise _RollBack
        except _RollBack:
            pass
        before.update(old)
        after.update(new)
        made = "; ".join(f"{s.start}..{s.end} {sites[s.ref].name if s.ref in sites and s.kind == 'site' else 'a location'} "
                         f"({s.matching} of {s.days} days)" for s in stays)
        log(f"preview 4:   {a.tail_number} [{a.status}]: {made}; missions {sum(old.values())} -> {sum(new.values())}")
    log(f"preview 4: {moved} aircraft with an inferred base moved, {same} did not")
    log(f"preview 4: their missions before {sum(before.values())} {dict(before)}")
    log(f"preview 4: their missions after {sum(after.values())} {dict(after)}")
    log(f"preview 4: all missions {Mission.objects.filter(source=source).count()}")


def run_preview(log=print):
    """One preview per call, so the worker's heartbeat goes on. Returns what ran, or None when all have run."""
    steps = (usual, radii, moves)
    if _done["steps"] >= len(steps):
        return None
    step = steps[_done["steps"]]
    _done["steps"] += 1
    try:
        step(log)
    except Exception as e:  # a preview must never get in the worker's way
        log(f"preview {step.__name__} failed: {type(e).__name__}: {e}")
    return f"preview: {step.__name__}"
