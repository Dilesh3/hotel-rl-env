"""Labour: work, cost, headcount, quits. Knows nothing about tools or text."""

from __future__ import annotations

from typing import Any

from hotel_rl_env.config import SHIFT_HOURS, ScenarioConfig, SimParams
from hotel_rl_env.rng import stream
from hotel_rl_env.sim.state import HotelState

SHIFTS_PER_FTE_DAY = 6 / 7  # six 8-hour shifts a week (48 h: S&E Acts, OSH Code)
_WORDS = {5: "five", 6: "six", 7: "seven"}  # shifts per FTE-week, spelled out
# The FTE definition every agent-visible text uses (the facts, operations, the headcount schema)
FTE_TEXT = f"one FTE works {_WORDS[round(7 * SHIFTS_PER_FTE_DAY)]} {SHIFT_HOURS}-hour shifts a week"
_SHIFT_MIN = SHIFT_HOURS * 60


def work_shifts(
    cfg: ScenarioConfig, departures: float, stayovers: float, arrivals: float, repair_hours: float
) -> dict[str, float]:
    """Mandatory work in 8-hour shifts per department (excludes discretionary PM): the rooms
    work plus each department's coverage floor (per room x rooms)."""
    p = cfg.params
    rooms = cfg.total_rooms
    return {
        "housekeeping": p.hk_floor_per_room * rooms
        + (departures * p.clean_min_departure + stayovers * p.clean_min_stayover) / _SHIFT_MIN,
        "front_desk": p.fd_floor_shifts
        + p.fd_floor_per_room * rooms
        + arrivals * p.fd_min_per_arrival / _SHIFT_MIN,
        "maintenance": p.maint_floor_per_room * rooms + repair_hours / SHIFT_HOURS,
    }


def capacity_shifts(filled: int) -> float:
    return filled * SHIFTS_PER_FTE_DAY


def labour_cost(
    work: float, capacity: float, wage_hourly: float, p: SimParams
) -> tuple[float, float]:
    """Return (cost, premium_hours) for one department-day.

    `work` is ALL work done that day, including preventive maintenance (the engine computes PM
    first, from `pm_shifts_available`, and passes repair + PM here). PM stays within spare
    capacity, so it raises cost only while work is below the paid floor (never above `capacity`)
    and never adds premium hours.
    """
    paid = max(min(work, capacity), p.paid_floor * capacity)
    excess = max(work - capacity, 0.0)
    cost = SHIFT_HOURS * wage_hourly * paid + SHIFT_HOURS * p.premium_rate * wage_hourly * excess
    return cost, SHIFT_HOURS * excess


def pm_shifts_available(work_maint: float, capacity: float) -> float:
    """Spare straight-time shifts for PM; PM never runs at the premium rate."""
    return max(0.0, capacity - work_maint)


def _requisition(state: HotelState, cfg: ScenarioConfig, dept: str, day: int) -> bool:
    """Open one requisition; recruiting is charged now unless the hire starts after the season."""
    start = day + cfg.params.hire_lead_days
    state.departments[dept].pending.append(start)
    if start < cfg.horizon_days:
        state.post("recruiting", cfg.params.recruit_cost)
        return True
    return False


def set_approved(
    state: HotelState, cfg: ScenarioConfig, dept: str, approved: int, day: int
) -> dict[str, Any]:
    d = state.departments[dept]
    p = cfg.params
    out: dict[str, Any] = {
        "requisitions": 0,
        "cancelled": 0,
        "released": 0,
        "recruiting": 0.0,
        "severance": 0.0,
    }
    d.approved = approved
    # Cancel pending first (recruiting is sunk), latest start first: sort by start day and keep
    # the earliest `keep` (dropping the tail); then release staff.
    d.pending.sort()
    keep = max(approved - d.filled, 0)
    if len(d.pending) > keep:
        out["cancelled"] = len(d.pending) - keep
        d.pending = d.pending[:keep]
    for _ in range(max(approved - d.filled - len(d.pending), 0)):
        if _requisition(state, cfg, dept, day):
            out["recruiting"] += p.recruit_cost
        out["requisitions"] += 1
    n_release = d.filled - approved
    if n_release > 0:
        d.filled = approved
        out["released"] = n_release
        out["severance"] = n_release * p.release_days * SHIFT_HOURS * d.wage_hourly
        state.post("severance", out["severance"])
    return out


def daily_quits(state: HotelState, cfg: ScenarioConfig, seed: int, day: int) -> dict[str, int]:
    """Quits among filled staff, then HR backfills by requisition at once."""
    quits: dict[str, int] = {}
    for dept, d in state.departments.items():
        annual = cfg.params.quits_annual[dept]
        mult = 1.0
        for from_day, sdept, m in cfg.quit_shocks:
            if sdept == dept and day >= from_day:
                mult *= m
        prob = min(1.0, (1 - (1 - annual) ** (1 / 365)) * mult)
        u = stream(seed, "quits", dept, day).random(d.filled)
        n = int((u < prob).sum())
        quits[dept] = n
        if n:
            d.filled -= n
            for _ in range(max(d.approved - d.filled - len(d.pending), 0)):
                _requisition(state, cfg, dept, day)
    return quits


def start_hires(state: HotelState, day: int) -> None:
    for d in state.departments.values():
        starting = sum(1 for s in d.pending if s <= day)  # <=: a 0-day notice starts tomorrow
        if starting:
            d.pending = [s for s in d.pending if s > day]
            d.filled += starting
