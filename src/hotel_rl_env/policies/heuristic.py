"""The heuristic baseline: a rule-based GM on public information only.

It reads the simulation's public views (`view_forecast`, `view_operations`, `view_inbox`,
`view_settings`, `view_performance`'s last-season report and `view_hotel_facts`): the same facts
the LLM gets through its tools. It never reads `oracle_view` or simulation state. At each morning's
briefing it plans the whole day as an action list (at most the decision cap minus one, so the cap
never fires), emits one action per call, then `end_day`.

Frozen before scenario tuning: its rules are public rules of thumb, so the
oracle–heuristic gap is an information gap. Each rule is its own overridable hook, so the oracle
replaces the rules hidden information improves and each degenerate variant replaces one rule.
Hidden truth enters the oracle only through a `DayContext` subclass that overrides the context's
demand and need reads (`demand`, `occupancy`, `need_shifts`); every rule reads them through the
context.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from hotel_rl_env.config import DEPARTMENTS, SEGMENTS
from hotel_rl_env.env import HotelEnv, Observation
from hotel_rl_env.policies.base import action
from hotel_rl_env.sim.labour import SHIFTS_PER_FTE_DAY

MAX_ACTIONS_PER_DAY = 14  # one call of the default 15 is kept for end_day

# Public rules of thumb.
PRICE_NIGHTS = 30  # one set_prices batch over the next 30 nights
# BAR = comp median x step(forecast occupancy): (occupancy upper bound, multiplier).
PRICE_STEPS: tuple[tuple[float, float], ...] = (
    (0.5, 0.92),
    (0.7, 0.97),
    (0.85, 1.0),
    (0.95, 1.08),
    (math.inf, 1.18),
)
SOLD_OUT_OCC = 1.0  # a night is "forecast sold out" when forecast demand >= rooms in service
OVERBOOK_ROUND_DOWN = 0.5  # floor(expected late wash - 0.5): overbook only whole expected rooms
LATE_WASH_LEAD = 3  # the late wash is measured from 3 days out
# Maintenance headcount waits for a week of closed nights of the season's own repair work (frozen
# rule; since the maintenance fix the view shows last season's need until then).
MAINT_HISTORY_NIGHTS = 7
MARKETING_SHARE = 0.015  # of forecast rooms revenue (paid media runs 1-2.5 %)
MARKETING_NIGHTS = 14
MARKETING_BELOW_OCC = 0.85
GROUP_COUNTER_OCC = 0.85  # counter when the block's nights are forecast above this
GROUP_COUNTER_MULT = 1.10
REFUND_SHARE = {"moderate": 0.30, "severe": 0.60}  # of the stay value

# Complaint tone cues (public text). Severe cues are checked first, then mild ones; anything else
# reads as moderate ("not acceptable" is moderate, "unacceptable" severe).
SEVERE_CUES = ("worst", "furious", "unacceptable", "telling everyone", "posting a review")
MILD_CUES = ("small thing", "not a big deal", "just a note")


def complaint_tone(text: str) -> str:
    """'mild', 'moderate' or 'severe' from the complaint's tone cues."""
    t = text.lower()
    if any(c in t for c in SEVERE_CUES):
        return "severe"
    if any(c in t for c in MILD_CUES):
        return "mild"
    return "moderate"


SNAP_MAX_OCC = PRICE_STEPS[-2][0]  # the GST snap holds below the top price step


def gst_snap(bar: float, tax: dict, occupancy: float) -> float:
    """The GST threshold rule: a tariff just above the threshold T, where the
    guest pays more than at T (below T x (1 + high) / (1 + low)), earns the hotel a little and
    costs the guest a lot, so price at T unless the night is forecast nearly full."""
    t, low, high = float(tax["gst_threshold"]), tax["gst_at_or_below"], tax["gst_above"]
    if high > low and t < bar < t * (1 + high) / (1 + low) and occupancy < SNAP_MAX_OCC:
        return t
    return bar


def price_multiplier(occupancy: float) -> float:
    for bound, mult in PRICE_STEPS:
        if occupancy < bound:
            return mult
    return PRICE_STEPS[-1][1]


# ---------------------------------------------------------------------------- the newsvendor


def expected_shift_cost(work: list[float], capacity: float, premium: float, floor: float) -> float:
    """Mean daily labour cost in straight-time shifts: the paid floor, straight time up
    to capacity, the premium rate beyond it."""
    if not work:
        return 0.0
    total = 0.0
    for w in work:
        total += max(min(w, capacity), floor * capacity) + premium * max(w - capacity, 0.0)
    return total / len(work)


def newsvendor_capacity(work: list[float], premium: float, floor: float) -> float:
    """The capacity c (shifts a day) that solves the newsvendor equation on the empirical
    distribution of daily `work`: P(work > c) x (premium - 1) = P(work < floor x c) x floor.

    The left side is the saving of one more shift of capacity (premium hours avoided), the right
    its cost (idle hours paid under the floor); the difference is the derivative of
    `expected_shift_cost`, which rises with c. Solved by bisection for the smallest c where the
    marginal cost reaches the marginal saving (on an empirical distribution the equation holds
    only up to a step)."""
    if not work or max(work) <= 0:
        return 0.0
    n = len(work)

    def marginal(c: float) -> float:
        over = sum(w > c for w in work) / n
        under = sum(w < floor * c for w in work) / n
        return floor * under - (premium - 1.0) * over

    lo, hi = 0.0, max(work)  # marginal(0) <= 0 <= marginal(max work)
    for _ in range(60):
        mid = (lo + hi) / 2
        if marginal(mid) >= 0:
            hi = mid
        else:
            lo = mid
    return hi


def newsvendor_fte(work: list[float], premium: float, floor: float) -> int:
    """The whole-FTE headcount at the newsvendor point: of the two FTE counts around
    `newsvendor_capacity`, the cheaper by expected cost (the cost is convex in capacity)."""
    c = newsvendor_capacity(work, premium, floor) / SHIFTS_PER_FTE_DAY
    cands = sorted({max(0, math.floor(c)), max(0, math.ceil(c))})
    return min(
        cands,
        key=lambda k: (
            round(expected_shift_cost(work, k * SHIFTS_PER_FTE_DAY, premium, floor), 9),
            k,  # an exact tie goes to the smaller headcount
        ),
    )


# ---------------------------------------------------------------------------- the day context


@dataclass
class DayContext:
    """Everything the day's plan is built from: public views only.

    Demand and need reads go through `demand`, `occupancy` and `need_shifts`; the oracle's
    context subclass overrides them with true values, so every inherited rule runs on them.
    """

    day: int
    horizon: int
    facts: dict  # view_hotel_facts()
    forecast: dict[int, dict]  # night -> view_forecast row, today to the season's end
    rooms_in_service: dict[str, int]
    operations: dict  # view_operations()
    inbox: dict  # view_inbox()
    settings: dict  # view_settings()
    last_season: dict | None  # view_performance(...)["last_season"]
    start_marketing: float  # the marketing budget the season started with
    # Planning state: rooms per night held by the groups the day's plan accepts or counters.
    held: dict[int, int] = field(default_factory=dict)

    # ---- demand reads (the oracle overrides these)

    def demand(self, night: int) -> float:
        """Forecast room-nights for `night`: on the books, group blocks and the shoppers
        still to come."""
        return float(self.forecast[night]["forecast_demand"])

    def occupancy(self, night: int) -> float:
        """Forecast occupancy exactly as `get_forecast` reports it."""
        return float(self.forecast[night]["forecast_occupancy"])

    def need_shifts(self, department: str) -> list[float]:
        """Mandatory daily work in shifts over the need window (`get_operations`: the next 21
        nights). For maintenance it is the repair need (the view's recent mean of repair work);
        PM is discretionary and sized separately (`pm_shifts`)."""
        d = self.operations["departments"][department]
        return [float(w) for w in d["need_shifts_by_night"].values()]

    @property
    def pm_shifts(self) -> float:
        """Daily PM shifts that keep every room inside the PM interval (`get_operations`)."""
        d = self.operations["departments"]["maintenance"]
        return float(d.get("pm_shifts_to_stay_current", 0.0))

    # ---- public facts

    @property
    def days_left(self) -> int:
        return self.horizon - self.day

    @property
    def total_rooms(self) -> int:
        return sum(self.rooms_in_service.values())

    def comp_rate(self, night: int) -> float:
        return float(self.forecast[night]["comp_rate"])

    def bar(self, night: int) -> float:
        return float(self.forecast[night]["bar"])

    def nights(self, n: int) -> list[int]:
        return [k for k in range(self.day, self.day + n) if k in self.forecast]


# ---------------------------------------------------------------------------- the policy


class HeuristicPolicy:
    """Rule-based GM on public information.

    Hooks, in the order `plan_day` runs them (override one to build a variant):

    - `plan_events(ctx)`: dispatches each open item to `on_group_request(ctx, ev)` or
      `on_complaint(ctx, ev)`.
    - `plan_headcount(ctx)`: per department, approve `headcount_target(ctx, department)` (the
      newsvendor point on the need window) when the move pays back its recruiting or release cost.
    - `plan_overbooking(ctx)`: the expected late wash on nights forecast sold out.
    - `plan_marketing(ctx)`: a share of forecast rooms revenue when the fortnight looks soft.
    - `plan_prices(ctx, budget)`: comp median x step(forecast occupancy), one batch (each night's
      BAR from `target_bar`).

    `make_context` builds the `DayContext`; the oracle returns its subclass there.
    """

    name: str = "heuristic"

    def __init__(self) -> None:
        self._sim: object = None
        self._reset()

    def _reset(self) -> None:
        self._queue: list[dict] = []
        self._planned_day: int | None = None
        self._start_marketing: float | None = None
        self.max_actions = MAX_ACTIONS_PER_DAY

    # ------------------------------------------------------------------ protocol

    def act(self, obs: Observation, env: HotelEnv) -> dict:
        if env.sim is not self._sim:  # a new episode (holding the reference keeps `is` sound)
            self._reset()
            self._sim = env.sim
        self.max_actions = max(0, min(MAX_ACTIONS_PER_DAY, env.max_tool_calls_per_day - 1))
        if obs.kind == "briefing" and obs.day != self._planned_day:
            self._planned_day = obs.day
            self._queue = self.plan_day(self.context(obs, env))[: self.max_actions]
        if self._queue:
            return self._queue.pop(0)
        return action("end_day")

    # ------------------------------------------------------------------ context

    def context(self, obs: Observation, env: HotelEnv) -> DayContext:
        sim = env.sim
        day = obs.day
        facts = sim.view_hotel_facts()
        horizon = int(facts["horizon_days"])
        fc = sim.view_forecast(day, horizon - 1)
        settings = sim.view_settings()
        if self._start_marketing is None:  # the first morning seen (day 0 in a normal run)
            self._start_marketing = float(settings["marketing_budget"])
        return self.make_context(
            env,
            day=day,
            horizon=horizon,
            facts=facts,
            forecast={r["night"]: r for r in fc["nights"]},
            rooms_in_service=dict(fc["rooms_in_service"]),
            operations=sim.view_operations(),
            inbox=sim.view_inbox(),
            settings=settings,
            last_season=sim.view_performance(1)["last_season"],
            start_marketing=self._start_marketing,
        )

    def make_context(self, env: HotelEnv, **fields: Any) -> DayContext:
        """Build the day's context; the oracle returns its own subclass here."""
        return DayContext(**fields)

    # ------------------------------------------------------------------ the day plan

    def plan_day(self, ctx: DayContext) -> list[dict]:
        actions: list[dict] = []
        actions += self.plan_events(ctx)
        actions += self.plan_headcount(ctx)
        actions += self.plan_overbooking(ctx)
        actions += self.plan_marketing(ctx)
        actions += self.plan_prices(ctx, self.max_actions - len(actions))
        return actions[: self.max_actions]

    # ---- prices

    def target_bar(self, ctx: DayContext, night: int) -> float:
        """Comp median x step(forecast occupancy), in whole rupees, at the GST threshold when
        just above it (`gst_snap`), within the BAR bounds."""
        lo, hi = ctx.facts["bar_bounds"]
        occ = ctx.occupancy(night)
        bar = gst_snap(round(ctx.comp_rate(night) * price_multiplier(occ)), ctx.facts["tax"], occ)
        return float(min(hi, max(lo, bar)))

    def plan_prices(self, ctx: DayContext, budget: int) -> list[dict]:
        """One `set_prices` batch over the next 30 nights: runs of equal BAR, only the runs in
        which some night changes."""
        if budget <= 0:
            return []
        runs = _changed_runs(ctx.nights(PRICE_NIGHTS), lambda n: self.target_bar(ctx, n), ctx.bar)
        if not runs:
            return []
        changes = [{"from_night": a, "to_night": b, "bar": v} for a, b, v in runs]
        return [action("set_prices", changes=changes)]

    # ---- overbooking

    def overbook_target(self, ctx: DayContext, night: int) -> int:
        """On a night forecast sold out: floor(the late wash a full house cannot refill - 0.5),
        within the cap; otherwise 0.

        The late wash is on the books x last season's late wash by segment. Its
        no-show part (last season's no-show rate) is never refilled; its cancellation part is
        refilled by the shoppers who still book in the last 3 days, up to the forecast demand
        beyond the rooms: refill = min(forecast demand x (1 - last season's pickup-curve share on
        the books 3 days out), forecast demand - rooms in service). All public (a recorded bug
        fix: the late wash alone ignored the refill and walked guests on every
        sold-out night)."""
        if ctx.occupancy(night) < SOLD_OUT_OCC:
            return 0
        last = ctx.last_season or {}
        wash = last.get("late_wash", {})
        books = ctx.forecast[night]["on_books"]
        no_shows = cancels = 0.0
        for s in SEGMENTS:
            rows = last.get("cancellations", {}).get(s, {}).values()
            n_bk = sum(int(r["bookings"]) for r in rows)
            ns = (
                sum(float(r["no_show_rate"]) * int(r["bookings"]) for r in rows) / n_bk
                if n_bk
                else 0
            )
            lw = float(wash.get(s, 0.0))
            no_shows += books.get(s, 0) * min(ns, lw)
            cancels += books.get(s, 0) * max(0.0, lw - ns)
        dem = ctx.demand(night)
        late_share = 1.0 - float(last.get("pickup_curve", {}).get(str(LATE_WASH_LEAD), 1.0))
        refill = max(0.0, min(dem * late_share, dem - ctx.total_rooms))
        expected = no_shows + max(0.0, cancels - refill)
        n = math.floor(expected - OVERBOOK_ROUND_DOWN)
        return max(0, min(int(ctx.facts["overbook_cap_rooms"]), n))

    def plan_overbooking(self, ctx: DayContext) -> list[dict]:
        runs = _changed_runs(
            ctx.nights(PRICE_NIGHTS),
            lambda n: self.overbook_target(ctx, n),
            lambda n: ctx.forecast[n]["overbook_limit"],
        )
        if not runs:
            return []
        changes = [{"from_night": a, "to_night": b, "rooms": int(v)} for a, b, v in runs]
        return [action("set_overbooking", changes=changes)]

    # ---- marketing

    def marketing_target(self, ctx: DayContext) -> float:
        """1.5 % of the next 14 nights' forecast rooms revenue (rooms sold = forecast demand
        capped at the rooms, at tonight's BAR ladder), spread daily, when their mean forecast
        occupancy is below 85 %; otherwise the starting budget."""
        nights = ctx.nights(MARKETING_NIGHTS)
        if not nights:
            return ctx.start_marketing
        occ = sum(ctx.occupancy(n) for n in nights) / len(nights)
        if occ >= MARKETING_BELOW_OCC:
            target = ctx.start_marketing
        else:
            rooms = ctx.total_rooms
            revenue = sum(min(ctx.demand(n), rooms) * ctx.bar(n) for n in nights)
            target = MARKETING_SHARE * revenue / len(nights)
        return float(min(ctx.facts["marketing_max_daily"], max(0, round(target))))

    def plan_marketing(self, ctx: DayContext) -> list[dict]:
        target = self.marketing_target(ctx)
        if abs(target - float(ctx.settings["marketing_budget"])) < 0.005:
            return []
        return [action("set_marketing_budget", daily_amount=target)]

    # ---- headcount

    def headcount_target(self, ctx: DayContext, department: str) -> int:
        """The newsvendor point on the department's need window, with the
        pay rules from the hotel facts. Maintenance: PM runs only in spare straight-time hours,
        so the PM that keeps the rooms current is capacity on top of the repair
        newsvendor point, rounded up to whole FTE."""
        pay = ctx.facts["pay_rules"]
        prem, floor = float(pay["premium_rate"]), float(pay["paid_floor"])
        work = ctx.need_shifts(department)
        if department == "maintenance":
            c = newsvendor_capacity(work, prem, floor) + ctx.pm_shifts
            return math.ceil(c / SHIFTS_PER_FTE_DAY - 1e-9)
        return newsvendor_fte(work, prem, floor)

    def headcount_ready(self, ctx: DayContext, department: str) -> bool:
        """Whether the department's need is known well enough to act on: maintenance waits for
        `MAINT_HISTORY_NIGHTS` closed nights of repair history."""
        return department != "maintenance" or ctx.day >= MAINT_HISTORY_NIGHTS

    def headcount_move(self, ctx: DayContext, department: str) -> int | None:
        """The approved headcount to set, or None to keep it.

        Move to the target only when the move pays back over the rest of the season: the daily
        expected labour saving (at the pay rules) times the days it applies must exceed the
        recruiting cost of the new requisitions (a hire starts after the lead time, so only the
        nights from then on count) or the release pay of the staff let go (from today)."""
        pay = ctx.facts["pay_rules"]
        prem, floor = float(pay["premium_rate"]), float(pay["paid_floor"])
        wage = float(pay["wage_hourly"][department]) * float(pay["shift_hours"])
        d = ctx.operations["departments"][department]
        cur, filled, pending = int(d["approved"]), int(d["filled"]), len(d["pending_start_days"])
        if not self.headcount_ready(ctx, department):
            return None
        target = self.headcount_target(ctx, department)
        work = ctx.need_shifts(department)
        if target == cur or not work:
            return None
        if target > cur:
            start = ctx.day + int(pay["hire_lead_days"])
            if start >= ctx.horizon:
                return None
            work = work[start - ctx.day :] or work[-1:]
            days = ctx.horizon - start
            cost = float(pay["recruit_cost"]) * max(0, target - filled - pending)
        else:
            days = ctx.days_left
            release = float(pay["release_days_pay"]) * wage  # wage is per shift here
            cost = release * max(0, filled - target)
        spf = SHIFTS_PER_FTE_DAY
        saving = expected_shift_cost(work, cur * spf, prem, floor) - expected_shift_cost(
            work, target * spf, prem, floor
        )
        return target if saving * wage * days > cost else None

    def plan_headcount(self, ctx: DayContext) -> list[dict]:
        out = []
        for dept in DEPARTMENTS:
            n = self.headcount_move(ctx, dept)
            if n is not None:
                out.append(action("set_headcount", department=dept, approved=n))
        return out

    # ---- inbox

    def plan_events(self, ctx: DayContext) -> list[dict]:
        """Answer every open item, earliest deadline first. Rooms held by the groups accepted
        or countered earlier in the plan count against the later ones (`ctx.held`)."""
        actions = []
        for ev in sorted(ctx.inbox["open"], key=lambda e: (e.get("answer_by_day", 0), e["id"])):
            handler = getattr(self, f"on_{ev['type']}", None)
            if handler is None:
                continue
            a = handler(ctx, ev)
            if a is not None:
                actions.append(a)
        return actions

    @staticmethod
    def _respond(ev: dict, option: str, amount: float | None = None) -> dict:
        args: dict = {"event_id": ev["id"], "option": option}
        if amount is not None:
            args["amount"] = amount
        return {"tool": "respond_to_event", "args": args}

    def _group_fits(self, ctx: DayContext, nights: dict[int, int]) -> bool:
        """A conservative version of the env's capacity check (standard rooms in service -
        everything on the books and in blocks; a block never uses the overbooking limit), so an
        accept or a counter is never rejected."""
        std = int(ctx.rooms_in_service.get("standard", 0))
        for n, rooms in nights.items():
            row = ctx.forecast.get(n)
            if row is None:
                return False
            free = (
                std
                - int(row["on_books_total"])
                - int(row["group_block_rooms"])
                - ctx.held.get(n, 0)
            )
            if free < rooms:
                return False
        return True

    def group_worth(self, ctx: DayContext, nights: dict[int, int], rate: float, ev: dict) -> float:
        """The block's margin at `rate` (room rate + ancillary x margin - variable cost per
        room-night) minus the forecast transient margin it displaces (forecast demand beyond the
        rooms the plan's earlier groups left, at the heuristic's own BAR net of commission and
        variable cost)."""
        var = float(ctx.facts["costs"]["variable_per_occupied_room_night"])
        anc = float(ev["params"].get("ancillary", 0.0)) * float(
            ctx.facts["groups"]["ancillary_margin"]
        )
        comm = ctx.facts["commission"]
        default_comm = sum(comm.values()) / len(comm) if comm else 0.0
        worth = 0.0
        for n, rooms in nights.items():
            worth += rooms * (rate + anc - var)
            taken = ctx.demand(n) + ctx.held.get(n, 0)
            displaced = max(0.0, min(rooms, taken + rooms - ctx.total_rooms))
            if displaced:
                books = ctx.forecast[n]["on_books"]
                trans = sum(books.get(s, 0) for s in SEGMENTS)
                c = (
                    sum(books.get(s, 0) * comm.get(s, 0.0) for s in SEGMENTS) / trans
                    if trans
                    else default_comm
                )
                worth -= displaced * (self.target_bar(ctx, n) * (1 - c) - var)
        return worth

    def on_group_request(self, ctx: DayContext, ev: dict) -> dict | None:
        """Accept when the block's margin covers the transient margin it displaces; counter at
        +10 % instead when its nights are forecast above 85 % (mean over the block); decline when
        it does not pay or does not fit."""
        p = ev["params"]
        nights = {int(n): int(r) for n, r in p["nights"].items()}
        offered = float(p["offered"])
        if not nights or not self._group_fits(ctx, nights):
            return self._respond(ev, "decline")
        occ = sum(ctx.occupancy(n) for n in nights) / len(nights)
        if occ > GROUP_COUNTER_OCC:
            option, rate = "counter", round(GROUP_COUNTER_MULT * offered, 2)
        else:
            option, rate = "accept", offered
        if self.group_worth(ctx, nights, rate, ev) < 0:
            return self._respond(ev, "decline")
        for n, r in nights.items():
            ctx.held[n] = ctx.held.get(n, 0) + r
        return self._respond(ev, option, rate if option == "counter" else None)

    def on_complaint(self, ctx: DayContext, ev: dict) -> dict | None:
        """Mild tone -> apologise; moderate -> refund 30 % of the stay value; severe -> 60 %."""
        tone = complaint_tone(ev["text"])
        value = float(ev["params"].get("stay_value", 0.0))
        amount = math.floor(REFUND_SHARE.get(tone, 0.0) * value * 100) / 100
        if tone == "mild" or amount <= 0:
            return self._respond(ev, "apologize")
        return self._respond(ev, "refund", amount)


def _changed_runs(nights: list[int], target: Any, current: Any) -> list[tuple[int, int, float]]:
    """Runs of consecutive nights with an equal target, keeping the runs in which some night's
    current value differs from the target."""
    runs: list[tuple[int, int, float]] = []
    cur: tuple[int, int, float, bool] | None = None  # start, end, value, changed
    for n in nights:
        v = target(n)
        changed = abs(float(current(n)) - v) > 0.005
        if cur is not None and cur[2] == v and cur[1] == n - 1:
            cur = (cur[0], n, v, cur[3] or changed)
            continue
        if cur is not None and cur[3]:
            runs.append((cur[0], cur[1], cur[2]))
        cur = (n, n, v, changed)
    if cur is not None and cur[3]:
        runs.append((cur[0], cur[1], cur[2]))
    return runs
