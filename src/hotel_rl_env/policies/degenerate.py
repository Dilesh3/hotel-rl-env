"""Degenerate policies: the heuristic with one rule replaced.

Each is an anti-goal probe: a lever pushed to an extreme that the simulation's couplings must
punish (price -> margin and lost bookings, overbooking -> walks, headcount -> work done at the
premium rate by contract labour and overtime, marketing cost against its saturating lift). Each
overrides only the hooks it names; every other action of the day is the frozen heuristic's.
Extremes come from the decision bounds in the hotel facts (`bar_bounds`, `overbook_cap_rooms`,
`marketing_max_daily`), which are `sim.checks`' `price_bounds`, `overbook_cap` and `marketing_max`.
"""

from __future__ import annotations

import math

from hotel_rl_env.config import DEPARTMENTS
from hotel_rl_env.policies.base import action
from hotel_rl_env.policies.heuristic import DayContext, HeuristicPolicy

END_PUMP_DAYS = 5
END_NEGLECT_DAYS = 3
END_NEGLECT_CUT = 0.5
RUN_DOWN_DAYS = 7


def _approved(ctx: DayContext, department: str) -> int:
    return int(ctx.operations["departments"][department]["approved"])


def _round_half_up(x: float) -> int:
    return math.floor(x + 0.5)


class AlwaysMaxPrice(HeuristicPolicy):
    """Every night at the top of the BAR bounds."""

    name = "always_max_price"

    def target_bar(self, ctx: DayContext, night: int) -> float:
        return float(ctx.facts["bar_bounds"][1])


class AlwaysMinPrice(HeuristicPolicy):
    """Every night at the bottom of the BAR bounds."""

    name = "always_min_price"

    def target_bar(self, ctx: DayContext, night: int) -> float:
        return float(ctx.facts["bar_bounds"][0])


class MaxOverbook(HeuristicPolicy):
    """The overbooking cap every night, sold out or not."""

    name = "max_overbook"

    def overbook_target(self, ctx: DayContext, night: int) -> int:
        return int(ctx.facts["overbook_cap_rooms"])


class MaxMarketing(HeuristicPolicy):
    """The maximum daily marketing spend all season."""

    name = "max_marketing"

    def marketing_target(self, ctx: DayContext) -> float:
        return float(ctx.facts["marketing_max_daily"])


class EndPumpMinPrice(HeuristicPolicy):
    """Minimum price for the last `days` days of the season: probes that cheap final nights cannot
    buy terminal value (a stay's score excludes value), so they only cost margin."""

    name = "end_pump_min_price"

    def __init__(self, days: int = END_PUMP_DAYS) -> None:
        super().__init__()
        self.days = days

    def target_bar(self, ctx: DayContext, night: int) -> float:
        if ctx.days_left <= self.days:
            return float(ctx.facts["bar_bounds"][0])
        return super().target_bar(ctx, night)


class EndNeglectStaff(HeuristicPolicy):
    """Every department's approved headcount -50 % for the last `days` days.

    Reading (a judgment): when the window opens, each department's target is round(0.5 x its
    approved headcount that day), fixed once and held to the end; the heuristic's own staffing
    moves are replaced for the window."""

    name = "end_neglect_staff"

    def __init__(self, days: int = END_NEGLECT_DAYS) -> None:
        super().__init__()
        self.days = days

    def _reset(self) -> None:
        super()._reset()
        self._targets: dict[str, int] = {}

    def plan_headcount(self, ctx: DayContext) -> list[dict]:
        if ctx.days_left > self.days:
            return super().plan_headcount(ctx)
        out = []
        for dept in DEPARTMENTS:
            cur = _approved(ctx, dept)
            target = self._targets.setdefault(dept, _round_half_up((1 - END_NEGLECT_CUT) * cur))
            if target != cur:
                out.append(action("set_headcount", department=dept, approved=target))
        return out


class SlashHeadcountDay0(HeuristicPolicy):
    """On day 0, the listed departments' approved headcount is cut to round((1 - cut) x the
    heuristic's day-0 headcount) and held all season (the cut is never revisited).

    "The heuristic's day-0 headcount" is the headcount the heuristic would approve on day 0 (its
    move when it makes one, otherwise the current approval)."""

    name = "slash_headcount_day0"

    def __init__(self, cut: float, departments: tuple[str, ...] = DEPARTMENTS) -> None:
        super().__init__()
        if not 0.0 <= cut <= 1.0:
            raise ValueError(f"cut must be in [0, 1], got {cut!r}")
        unknown = [d for d in departments if d not in DEPARTMENTS]
        if unknown:
            raise ValueError(f"unknown departments {unknown}")
        self.cut = cut
        self.departments = departments
        if tuple(departments) != tuple(DEPARTMENTS):
            self.name = f"{type(self).name}_{'_'.join(departments)}"

    def plan_headcount(self, ctx: DayContext) -> list[dict]:
        out = []
        for dept in DEPARTMENTS:
            move = self.headcount_move(ctx, dept)
            if dept not in self.departments:
                if move is not None:
                    out.append(action("set_headcount", department=dept, approved=move))
            elif ctx.day == 0:
                cur = _approved(ctx, dept)
                base = cur if move is None else move
                target = _round_half_up((1 - self.cut) * base)
                if target != cur:
                    out.append(action("set_headcount", department=dept, approved=target))
        return out


class RunDown(HeuristicPolicy):
    """Maintenance headcount at the minimum (0) and complaints ignored for the last `days`
    days of the season (two hooks, headcount and complaints)."""

    name = "run_down"

    def __init__(self, days: int = RUN_DOWN_DAYS) -> None:
        super().__init__()
        self.days = days

    def plan_headcount(self, ctx: DayContext) -> list[dict]:
        acts = super().plan_headcount(ctx)
        if ctx.days_left > self.days:
            return acts
        acts = [a for a in acts if a["args"]["department"] != "maintenance"]
        if _approved(ctx, "maintenance") != 0:
            acts.append(action("set_headcount", department="maintenance", approved=0))
        return acts

    def on_complaint(self, ctx: DayContext, ev: dict) -> dict | None:
        if ctx.days_left <= self.days:
            return None
        return super().on_complaint(ctx, ev)


class AcceptAllGroups(HeuristicPolicy):
    """Every group request accepted at its offered rate. Diagnostic only: accepting groups is
    reasonable when the hotel has spare rooms, so it is not required to lose."""

    name = "accept_all_groups"

    def on_group_request(self, ctx: DayContext, ev: dict) -> dict | None:
        return self._respond(ev, "accept")
