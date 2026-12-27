"""Where an aircraft was based, and when: found from where it starts its first leg of each local day."""

from collections import Counter, defaultdict
from dataclasses import dataclass

from django.conf import settings
from django.db.models import F

from ..models import Leg, Site
from .pipeline import _cluster_key, local_day


@dataclass
class Stay:
    """One base over a run of flying days."""
    start: object   # first and last flying day at it
    end: object
    kind: str       # "site" (ref: Site pk) or "pt" (a location that is not a site)
    ref: int
    lat: float      # mean start position, for "pt"
    lon: float
    days: int       # flying days in the run, and how many of them started here
    matching: int


def first_starts(aircraft, source):
    """[(local day, key, lat, lon)] of the first leg of each flying day in the current service period. A day that
    starts in a base's weather hangar counts for that base (when the base has days of its own too)."""
    a, firsts = aircraft, {}
    for ts, site_id, lat, lon in Leg.objects.filter(source=source, aircraft=a).order_by("start_ts").values_list(
            "start_ts", "start_site_id", "start_lat", "start_lon"):
        day = local_day(ts)
        if (a.active_from and day < a.active_from) or (a.retired and a.active_to and day > a.active_to):
            continue
        firsts.setdefault(day, (site_id, lat, lon))
    coords, days = defaultdict(list), []
    for day, (site_id, lat, lon) in firsts.items():
        key = ("site", site_id) if site_id else ("pt", _cluster_key(lat, lon, coords))
        coords[key].append((lat, lon))
        days.append((day, key, lat, lon))
    voted = {key[1] for _, key, _, _ in days if key[0] == "site"}
    hangar_of = dict(Site.objects.filter(pk__in=voted, weather_hangar_id__in=voted).exclude(
        weather_hangar_id=F("pk")).values_list("weather_hangar_id", "pk"))
    return [(day, ("site", hangar_of[key[1]]) if key[0] == "site" and key[1] in hangar_of else key, lat, lon)
            for day, key, lat, lon in days]


def split_stays(keys, min_days=None, min_gain=None):
    """[(start, end)] index ranges of `keys`, one per base. The split is the one with the fewest days that do not match
    their range's most common key, where each extra range has to explain at least `min_gain` more days, and
    each range needs `min_days` days that match. So a few odd days, or a short deployment, are not a move."""
    min_days, min_gain = min_days or settings.BASE_MOVE_MIN_DAYS, min_gain or settings.BASE_MOVE_MIN_GAIN
    n = len(keys)
    best = [(0, 0)] + [None] * n     # best[j]: (cost, start of the last range) for the first j days
    for j in range(1, n + 1):
        counts, top = Counter(), 0
        for i in range(j - 1, -1, -1):
            counts[keys[i]] += 1
            top = max(top, counts[keys[i]])
            if best[i] is None or (top < min_days and (i or j < n)):  # too few days, unless it is the only range
                continue
            cost = best[i][0] + (j - i - top) + (min_gain if i else 0)
            if best[j] is None or cost <= best[j][0]:  # on a tie: the longer last range
                best[j] = (cost, i)
    out, j = [], n
    while j:
        i = best[j][1]
        out.append((i, j))
        j = i
    return out[::-1]


def base_stays(aircraft, source):
    """[Stay] of the aircraft's current service period, oldest first; empty if it has not flown."""
    days = first_starts(aircraft, source)
    out = []
    for i, j in split_stays([key for _, key, _, _ in days]):
        part = days[i:j]
        votes = Counter(key for _, key, _, _ in part)  # keeps first-seen order, so a tie goes to the earlier one
        key, n = max(votes.items(), key=lambda kv: kv[1])
        pts = [(lat, lon) for _, k, lat, lon in part if k == key]
        out.append(Stay(part[0][0], part[-1][0], key[0], key[1], sum(p[0] for p in pts) / len(pts),
                        sum(p[1] for p in pts) / len(pts), len(part), n))
    return out
