"""Read-only preview: what would change if the sites that were widened automatically on weak evidence went back to the
radius they had before. Temporary: it is removed when that is decided. Runs once after each worker start, in its spare
time, a little per call so the heartbeat goes on, and writes the figures to the worker's log.

Nothing is saved. Legs are classified again in memory; the missions that follow are built by the real pipeline inside a
transaction that is always rolled back."""

import re
from collections import Counter
from datetime import timedelta

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from . import rawstore
from .geo import SiteIndex, haversine_m
from .models import Aircraft, Leg, Mission, Site

LANDINGS_NEEDED = 2     # fewer observed landings than this in the added ring is weak evidence (as auto_expand_radii)
HEXES_PER_CALL = 10
_state = {"run": None, "done": False}


class _RollBack(Exception):
    pass


def weak_sites(source):
    """({site pk: radius before the first automatic widening}, number whose radius was changed by hand since)."""
    out, by_hand = {}, 0
    for site in Site.objects.filter(is_active=True, notes__contains="Radius widened automatically from"):
        steps = re.findall(r"widened automatically from (\d+) m to (\d+) m", site.notes)
        old = int(steps[0][0])
        landed = sum(haversine_m(site.lat, site.lon, lat, lon) > old for lat, lon in Leg.objects.filter(
            source=source, end_site=site, end_state=Leg.LANDED).values_list("end_lat", "end_lon"))
        if landed >= LANDINGS_NEEDED:
            continue
        if site.radius_m != int(steps[-1][1]):
            by_hand += 1
            continue
        out[site.pk] = old
    return out, by_hand


def _outcome(r):
    return (r.start_site.pk if r.start_site else None, r.end_site.pk if r.end_site else None, r.end_state, r.confidence)


def changed_legs(source, hexid, now_index, then_index):
    """({leg pk: outcome with the old radii} for the legs that would differ, legs, legs not as stored)."""
    from .inference.legs import classify, segment, stitch
    from .inference.pipeline import _points_in_order
    from .sources import get_adapter
    stored = {ts: (pk, tuple(rest)) for pk, ts, *rest in Leg.objects.filter(source=source, hex=hexid).values_list(
        "pk", "start_ts", "start_site_id", "end_site_id", "end_state", "confidence")}
    out, n, odd = {}, 0, 0
    for raw in stitch(segment(_points_in_order(source, hexid, get_adapter(source)))):
        n += 1
        now, then = _outcome(classify(raw, now_index)), _outcome(classify(raw, then_index))
        pk, saved = stored.get(raw.points[0].ts_utc, (None, None))
        odd += saved != now
        if now != then and pk:
            out[pk] = then
    return out, n, odd


def _missions(source):
    return {(a, ts): rest for a, ts, *rest in Mission.objects.filter(source=source).values_list(
        "aircraft_id", "start_ts", "end_ts", "label", "origin_site_id", "destination_site_id")}


def _bases():
    return dict(Aircraft.objects.filter(status__in=Aircraft.VISIBLE, base__isnull=True).values_list(
        "pk", "inferred_base_id"))


def trial(source, radii, legs):
    """Missions, inferred bases, landing rate and sites that would widen again, with `radii` {site pk: radius} and `legs`
    {leg pk: outcome} in place. Always rolled back."""
    from .inference.pipeline import build_missions, infer_bases
    from .resolution import auto_radius_ok, diagnose, landing_rate, radius_suggestions
    out = {}
    try:
        with transaction.atomic():
            for pk, radius in radii.items():
                Site.objects.filter(pk=pk).update(radius_m=radius)
            for pk, (start, end, state, conf) in legs.items():
                Leg.objects.filter(pk=pk).update(start_site=start, end_site=end, end_state=state, confidence=conf)
            infer_bases(source)
            build_missions(source)
            out["missions"], out["bases"] = _missions(source), _bases()
            seen = Leg.objects.filter(source=source, aircraft__status__in=Aircraft.VISIBLE)
            out["rate"] = landing_rate(seen, source)
            recent = seen.filter(start_ts__gte=timezone.now() - timedelta(days=90))
            out["widen"] = sum(auto_radius_ok(s, new, near) and s.pk in radii for s, _, new, near in radius_suggestions(
                diagnose(recent, source), limit=None, landings_only=True))
            raise _RollBack
    except _RollBack:
        pass
    return out


def _labels(missions):
    return dict(sorted(Counter(m[1] for m in missions.values()).items()))


def _differences(before, after):
    """(only before, only after, in both but with another label, hospital or end)."""
    return (len(before.keys() - after.keys()), len(after.keys() - before.keys()),
            sum(before[k] != after[k] for k in before.keys() & after.keys()))


def preview(log):
    """Yields after each part of the work."""
    from .inference.pipeline import hexes_near, local_day
    source = settings.PRIMARY_SOURCE
    radii, by_hand = weak_sites(source)
    sites = {s.pk: s for s in Site.objects.filter(is_active=True)}
    weak = [sites[pk] for pk in radii]
    log(f"preview: {len(weak)} weakly supported sites ({sum(s.reviewed for s in weak)} reviewed; "
        f"{dict(Counter(s.site_type for s in weak))}); {by_hand} more left out: radius changed by hand since")
    if not weak:
        return
    now_index = SiteIndex(sites.values())
    then_sites = list(Site.objects.filter(is_active=True))
    for s in then_sites:
        s.radius_m = radii.get(s.pk, s.radius_m)
    then_index = SiteIndex(then_sites)
    hexes = sorted(hexes_near(source, [(s.lat, s.lon, s.radius_m) for s in weak]) & rawstore.hexes(source))
    log(f"preview: {len(hexes)} aircraft to check")
    yield
    changed, total, odd = {}, 0, 0
    for i, hexid in enumerate(hexes, 1):
        legs, n, o = changed_legs(source, hexid, now_index, then_index)
        changed.update(legs)
        total, odd = total + n, odd + o
        if i % HEXES_PER_CALL == 0:
            yield
    visible = set(Leg.objects.filter(pk__in=changed, aircraft__status__in=Aircraft.VISIBLE).values_list("pk", flat=True))
    log(f"preview: {total} legs classified, {odd} not as stored; {len(changed)} would change, {len(visible)} of them of "
        "tracked aircraft")
    arrivals, moves, months, start_moves = Counter(), Counter(), Counter(), 0
    for pk, start, end, state, ts in Leg.objects.filter(pk__in=visible).values_list(
            "pk", "start_site_id", "end_site_id", "end_state", "start_ts"):
        new_start, new_end, new_state, _ = changed[pk]
        months[f"{local_day(ts):%Y-%m}"] += 1
        start_moves += start != new_start
        if (end, state) != (new_end, new_state):
            same = "same site" if end == new_end else "another site" if new_end else "no site"
            moves[f"{state} -> {new_state}, {same}"] += 1
        if end != new_end:
            arrivals[end] -= 1
            arrivals[new_end] += 1
    log(f"preview: departures that would get another site or none: {start_moves}")
    log(f"preview: arrivals that would change: {dict(moves)}")
    log(f"preview: changed legs by month: {dict(sorted(months.items()))}")
    at_weak = Leg.objects.filter(source=source, end_site__in=radii, aircraft__status__in=Aircraft.VISIBLE).count()
    log(f"preview: arrivals at these sites {at_weak} -> {at_weak + sum(arrivals[pk] for pk in radii)}")
    for pk, n in sorted(((pk, n) for pk, n in arrivals.items() if pk in sites), key=lambda x: x[1])[:12]:
        log(f"preview:   {sites[pk].name}: {n:+d} arrivals")
    yield

    stored, bases = _missions(source), _bases()
    control = trial(source, {}, {})
    log(f"preview: control, nothing reset: missions gone, new, different from stored {_differences(stored, control['missions'])}")
    yield
    after = trial(source, radii, changed)
    was, will = control["missions"], after["missions"]
    log(f"preview: missions {len(was)} {_labels(was)}")
    log(f"preview: missions after {len(will)} {_labels(will)}")
    log(f"preview: missions gone, new, different {_differences(was, will)}")
    kinds = Counter(f"{was[k][1]} -> {will[k][1]}" for k in was.keys() & will.keys() if was[k] != will[k])
    log(f"preview: different ones by type: {dict(kinds)}")
    log(f"preview: inferred bases that would change: {sum(control['bases'][a] != b for a, b in after['bases'].items())}")
    for name, (rate, resolved, n) in (("now", control["rate"]), ("after", after["rate"])):
        log(f"preview: resolved landings {name}: {resolved} of {n} ({100 * (rate or 0):.2f}%)")
    log(f"preview: sites that would widen again on observed landings: {after['widen']}")
    unchanged = _missions(source) == stored and _bases() == bases and all(
        Site.objects.get(pk=pk).radius_m == sites[pk].radius_m for pk in radii)
    log(f"preview: done; stored figures unchanged: {unchanged}")


def run_preview(log=print):
    """The next part of the preview. Returns True if there was one, False when it has finished."""
    if _state["done"]:
        return False
    try:
        if _state["run"] is None:
            _state["run"] = preview(log)
        next(_state["run"])
    except StopIteration:
        _state["done"] = True
    except Exception as e:  # a preview must never get in the worker's way
        _state["done"] = True
        log(f"preview failed: {type(e).__name__}: {e}")
    return True
