"""Rooms: wear, breakdowns, mandatory repairs and preventive maintenance.

Room status lifecycle: ``in_service`` -> (breakdown) ``out_of_order`` -> (repair completes)
``returning`` -> (next morning, ``return_repaired``) ``in_service``. A room that finished its repair
on day d is still unsellable on day d and sellable again on day d + 1. The engine calls
``return_repaired`` at the start of each day, before seating, and ``apply_repairs`` at the end
(after ``repair_hours_due`` has been costed).
"""

from __future__ import annotations

import math

from hotel_rl_env.config import ScenarioConfig, SimParams
from hotel_rl_env.rng import stream
from hotel_rl_env.sim.labour import SHIFT_HOURS
from hotel_rl_env.sim.state import IN_SERVICE, OUT_OF_ORDER, RETURNING, HotelState, Room


def wear(room: Room, p: SimParams) -> None:
    """Apply the wear of one occupied night."""
    room.condition = max(0.0, room.condition - p.wear_per_night)


def breakdown_prob(condition: float, p: SimParams) -> float:
    return min(1.0, p.breakdown_base * math.exp(p.breakdown_slope * (1.0 - condition)))


def draw_tier(p: SimParams, u: float) -> str:
    """The repair tier at uniform `u`: cumulative shares in the order of `repair_tiers`."""
    acc = 0.0
    for name, tier in p.repair_tiers.items():
        acc += tier.share
        if u < acc:
            return name
    return next(n for n, t in reversed(p.repair_tiers.items()) if t.share > 0)


def daily_breakdowns(state: HotelState, cfg: ScenarioConfig, seed: int, day: int) -> list[str]:
    """Break in-service rooms (one keyed uniform per room-day); return the broken room ids. A
    broken room's repair tier comes from its own keyed stream, so the tier table moves no other
    draw."""
    p = cfg.params
    broken: list[str] = []
    for room in state.rooms:
        if room.status != IN_SERVICE:
            continue
        if float(stream(seed, "breakdown", room.id, day).random()) < breakdown_prob(
            room.condition, p
        ):
            tier = draw_tier(p, float(stream(seed, "breakdown_tier", room.id, day).random()))
            room.status = OUT_OF_ORDER
            room.tier = tier
            room.repair_hours_left = p.repair_tiers[tier].hours
            broken.append(room.id)
    return broken


def _hours_today(room: Room, p: SimParams) -> float:
    return min(room.repair_hours_left, p.repair_hours_per_day)


def repair_hours_due(state: HotelState, p: SimParams) -> float:
    """Repair work for the day: each room's remaining hours, at most `repair_hours_per_day`."""
    return sum(_hours_today(r, p) for r in state.rooms if r.status == OUT_OF_ORDER)


def apply_repairs(state: HotelState, p: SimParams) -> list[str]:
    """Do the day's repair hours (all mandatory); return the ids of rooms completed today.

    A completed room becomes ``returning`` and posts its tier's parts; it is back in service
    after the next ``return_repaired``. Labour for the hours is costed by the engine."""
    done: list[str] = []
    for room in state.rooms:
        if room.status != OUT_OF_ORDER:
            continue
        room.repair_hours_left -= _hours_today(room, p)
        if room.repair_hours_left <= 1e-9:
            room.repair_hours_left = 0.0
            state.post("repair_parts", p.repair_tiers[room.tier].parts)
            room.tier = ""
            room.status = RETURNING
            done.append(room.id)
    return done


def return_repaired(state: HotelState) -> list[str]:
    """Start of day: rooms repaired on an earlier day go back into service."""
    back: list[str] = []
    for room in state.rooms:
        if room.status == RETURNING:
            room.status = IN_SERVICE
            back.append(room.id)
    return back


def pm_overdue_all(state: HotelState, day: int, p: SimParams) -> int:
    """Rooms past the PM threshold on `day` whatever their status: the count `new_state` stores
    as `counters["pm_overdue_start"]`, so the rooms terminal compares like with like (X20)."""
    return sum(1 for r in state.rooms if day - r.last_pm_day > p.pm_overdue_days)


def pm_hours_used(count: int, p: SimParams) -> float:
    return count * p.pm_hours


def apply_pm(state: HotelState, day: int, pm_shifts: float, p: SimParams) -> int:
    """PM visits the most overdue in-service rooms first within ``pm_shifts`` (8 h each).

    Sets condition 1.0 and last_pm_day = day; returns the visit count (hours = count x pm_hours)."""
    n = int(pm_shifts * SHIFT_HOURS / p.pm_hours + 1e-9)
    if n <= 0:
        return 0
    order = sorted(
        (r for r in state.rooms if r.status == IN_SERVICE), key=lambda r: (r.last_pm_day, r.id)
    )
    for room in order[:n]:
        room.condition = 1.0
        room.last_pm_day = day
    return min(n, len(order))
