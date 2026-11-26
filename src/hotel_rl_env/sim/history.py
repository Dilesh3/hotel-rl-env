"""Last season's history: what the PMS reports about the same season a year ago.

`last_season(cfg, seed)` runs the scenario once under the absentee GM (only `end_day`: rack
ladder, no overbooking, starting marketing and headcount, contracted groups kept, requests
declined, complaints unanswered) with every short-notice shock removed, on its own seed
`stable_hash(("history", seed))`. It never touches the caller's simulation or its streams.
The result is cached per (config hash, seed) in-process.
"""

from __future__ import annotations

import copy
from collections import OrderedDict
from typing import Any

from hotel_rl_env.config import SEGMENTS, ScenarioConfig, config_hash
from hotel_rl_env.rng import stable_hash
from hotel_rl_env.sim.state import Booking

LEAD_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("0-3", 0, 3),
    ("4-14", 4, 14),
    ("15-30", 15, 30),
    ("31+", 31, 10_000),
)
CURVE_LEADS: tuple[int, ...] = (0, 1, 3, 7, 14, 21, 30, 45, 60, 90)
LATE_WASH_DAYS = 3
WASH_DAYS_OUT: tuple[int, ...] = (3, 1, 0)  # the wash reported from these days before arrival

# Last season is deterministic per (config, seed), so recent reports are kept; the bound keeps a
# long training process (many generated configs and seeds) from growing without limit. About
# 13 KiB a report, so the bound costs about 13 MB and no calibration run cycles through it.
HISTORY_CACHE_SIZE = 1024
_CACHE: OrderedDict[tuple[str, int], dict[str, Any]] = OrderedDict()


def last_season(cfg: ScenarioConfig, seed: int) -> dict[str, Any]:
    key = (config_hash(cfg), seed)
    if key in _CACHE:
        _CACHE.move_to_end(key)
    else:
        _CACHE[key] = _run(cfg, seed)
        while len(_CACHE) > HISTORY_CACHE_SIZE:
            _CACHE.popitem(last=False)
    return copy.deepcopy(_CACHE[key])


def _bucket(lead: int) -> str:
    return next(name for name, lo, hi in LEAD_BUCKETS if lo <= lead <= hi)


def _on_books_days(b: Booking, night: int) -> tuple[int, int] | None:
    """Days t (mornings) on which `b` was on the books for `night`: [booked_day + 1, end]."""
    end = night
    if b.status == "cancelled" and b.cancel_day is not None:
        end = min(end, b.cancel_day)
    elif b.status == "no_show":  # released on its arrival day, for every night of the stay
        end = min(end, b.arrival)
    first = b.booked_day + 1
    return (first, end) if first <= end else None


def _wash(bookings: list[Booking], seg: str, days_out: int) -> float:
    """The share of a segment's bookings on the books `days_out` days before arrival (booked by
    then, not cancelled before then) that then cancel or do not show. On the books 0 days out is
    the morning of arrival: a booking made on its arrival day is not counted, and no booking
    cancels on its arrival day, so that wash is the no-show rate a full house cannot refill."""
    held = [
        b
        for b in bookings
        if b.segment == seg
        and b.booked_day <= b.arrival - max(days_out, 1)
        and (b.cancel_day is None or b.cancel_day >= b.arrival - days_out)
    ]
    washed = sum(b.status in ("cancelled", "no_show") for b in held)
    return round(washed / len(held), 4) if held else 0.0


def _run(cfg: ScenarioConfig, seed: int) -> dict[str, Any]:
    from hotel_rl_env.sim.engine import Simulation  # engine imports views, views import us

    hcfg = cfg.model_copy(update={"shocks": []})
    sim = Simulation(hcfg, stable_hash(("history", seed)), with_history=False)
    while not sim.done:
        sim.end_day()
    st = sim.state
    H, total = cfg.horizon_days, cfg.total_rooms
    max_lead = max(cfg.params.segments[s].lead_max for s in SEGMENTS)

    # On the books by night and lead (days before arrival): difference arrays over leads.
    diff = [[0] * (max_lead + 2) for _ in range(H)]
    for b in st.bookings:
        for n in range(b.arrival, b.last_night + 1):
            span = _on_books_days(b, n)
            if span is None:
                continue
            lo_lead, hi_lead = max(n - span[1], 0), min(n - span[0], max_lead)
            if lo_lead <= hi_lead:
                diff[n][lo_lead] += 1
                diff[n][hi_lead + 1] -= 1
    on_books: list[list[int]] = []
    for n in range(H):
        acc, row = 0, []
        for lead in range(max_lead + 1):
            acc += diff[n][lead]
            row.append(acc)
        on_books.append(row)

    nights = []
    for ns in st.night_stats:
        occ = sum(ns.occupied.values())
        nights.append(
            {
                "night": ns.day,
                "occupancy": round(occ / total, 4),
                "rooms_sold": occ,
                "adr": round(ns.room_revenue / occ, 2) if occ else 0.0,
                "on_books_by_lead": on_books[ns.day],
            }
        )
    curve = {}
    for lead in CURVE_LEADS:
        if lead > max_lead:
            continue
        shares = [on_books[n][lead] / on_books[n][0] for n in range(H) if on_books[n][0]]
        curve[str(lead)] = round(sum(shares) / len(shares), 4) if shares else 0.0

    # Cancellation and no-show rates by segment and lead bucket; the late wash.
    rates: dict[str, dict[str, dict[str, float | int]]] = {}
    late_wash: dict[str, float] = {}
    wash_by_days_out: dict[str, dict[str, float]] = {str(k): {} for k in WASH_DAYS_OUT}
    for seg in SEGMENTS:
        rows: dict[str, dict[str, float | int]] = {}
        for name, _lo, _hi in LEAD_BUCKETS:
            bs = [
                b
                for b in st.bookings
                if b.segment == seg and _bucket(b.arrival - b.booked_day) == name
            ]
            n = len(bs)
            rows[name] = {
                "bookings": n,
                "cancel_rate": round(sum(b.status == "cancelled" for b in bs) / n, 4) if n else 0.0,
                "no_show_rate": round(sum(b.status == "no_show" for b in bs) / n, 4) if n else 0.0,
            }
        rates[seg] = rows
        for k in WASH_DAYS_OUT:
            wash_by_days_out[str(k)][seg] = _wash(st.bookings, seg, k)
        late_wash[seg] = wash_by_days_out[str(LATE_WASH_DAYS)][seg]

    blocked = sum(sum(g.nights.values()) for g in st.groups)
    picked = sum(sum((g.picked or {}).values()) for g in st.groups)
    spend = list(st.adstock)
    return {
        "nights": nights,
        "pickup_curve": curve,
        "cancellations": rates,
        "late_wash": late_wash,
        "wash_by_days_out": wash_by_days_out,
        "group_wash": {
            "blocks": len(st.groups),
            "room_nights_blocked": blocked,
            "room_nights_picked": picked,
            "wash": round(1 - picked / blocked, 4) if blocked else 0.0,
        },
        "marketing": {
            "total": round(sum(spend), 2),
            "daily_mean": round(sum(spend) / len(spend), 2) if spend else 0.0,
        },
        "maintenance": {
            "repair_shifts_per_day": round(
                sum(ns.work["maintenance"] for ns in st.night_stats) / len(st.night_stats), 3
            )
            if st.night_stats
            else 0.0,
            "breakdowns": sum(ns.breakdowns for ns in st.night_stats),
        },
    }
