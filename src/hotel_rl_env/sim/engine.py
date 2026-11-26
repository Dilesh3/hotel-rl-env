"""Simulation engine: owns the state, runs the warm-up, applies decisions, advances days.

The read-only views (`view_*`, `oracle_view`) are inherited from `sim.views.SimulationViews`; this
module holds only the rules.

## The fixed order of `end_day(d)` (a contract; tests pin parts of it)

 0. (Morning, done at the end of the previous end_day or in __init__) rooms repaired yesterday go
    back into service (`rooms.return_repaired`).
 1. Booking requests made on day d, for nights d .. d + lead_max in the season. Per night, the
    segments' shoppers interleave by shopper index; each shopper books by multinomial logit
    (`reservations.try_book`). `state.requests[(night, d, segment)]` gets the shopper count and
    `NightStats.shoppers` / `bookings` the day's totals.
 2. Cancellations due on day d (`process_cancellations`, cancel_day <= d).
 3. Group cut-offs (`events.group_cutoffs`; it posts the attrition fees itself).
 4. Night d: arrivals; no-shows are released (`release_booking`, status "no_show"); `seat_night`
    upgrades, then walks (it posts the walk cost); every walked guest gets a `walk_record`; seated
    guests go in house, get a room (see `_assign_rooms`) whose condition is recorded on the
    booking, and pay the night (`post_night_revenue`; group bookings pay the block rate with no
    commission, plus ancillary x `ancillary_margin`).
 5. Departures on the morning of d: every booking whose stay ended last night is "departed"; each
    one that slept at least one night gets a `stay_record`. The day's stay and walk records answer
    the survey. (Complaints are drawn in step 8 from these departures.)
 6. Labour: mandatory work from departures, stayovers, arrivals and `repair_hours_due`; PM shifts =
    `pm_shifts_available(repair work, capacity)` and `apply_pm`; then `labour_cost` per department,
    maintenance on repair + PM shifts (PM at straight time, never premium; X21/C4); then
    `apply_repairs`; then wear for the rooms occupied tonight; then `daily_breakdowns`.
 7. `daily_quits` with backfill, then `start_hires(d + 1)`.
 8. Events: `expire_events(d + 1)` closes items whose last answerable day was d, then
    `generate_events(d + 1, departed)` writes tomorrow morning's inbox (not on the last day).
    So `deadline_day` is the first day an item can no longer be answered: a group request
    (deadline 3) is answerable on 3 days, a complaint on 2, market news is shown for 1.
 9. The marketing budget is spent and appended to `adstock`; fixed and variable costs are posted;
    the ledger closes (day d's profit).
10. `day += 1`, then step 0 for the new morning. On the last day:
    - `expire_events(final=True)` (every open item takes its default);
    - every in-house booking gets its (owed) `stay_record`;
    - terminal = `guest_terminal(stays)` + rooms terminal, where rooms terminal =
      -(PM-overdue rooms at the end - at the start) x pm_hours x maintenance wage (X20).
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Any, SupportsIndex

from hotel_rl_env.config import DEPARTMENTS, SEGMENTS, ScenarioConfig
from hotel_rl_env.sim import demand, events, guests, labour, market, reservations
from hotel_rl_env.sim import rooms as room_ops
from hotel_rl_env.sim.checks import (
    DecisionError,
    as_int,
    as_number,
    headcount_max,
    marketing_max,
    night_range,
    no_overlap,
    overbook_cap,
    price_bounds,
)
from hotel_rl_env.sim.state import IN_SERVICE, Booking, NightStats, Room, new_state
from hotel_rl_env.sim.views import SimulationViews

WARMUP_DAYS = 90  # days -90..-1: bookings and cancellations only


@dataclass
class DayResult:
    profit: float
    terminal_value: float
    done: bool


class Simulation(SimulationViews):
    def __init__(
        self, cfg: ScenarioConfig, seed: SupportsIndex, *, with_history: bool = True
    ) -> None:
        self.cfg = cfg
        # an int, whatever integer type came in: keys hash repr(seed), and np.int64(3) is not 3
        seed = self.seed = operator.index(seed)
        self.with_history = with_history
        self.terminal_value = 0.0
        H = cfg.horizon_days
        # The forecast-error table: views read it and never draw randomness.
        self._fc_error = [
            [market.forecast_error(cfg, seed, n, 7 * w) for w in range((H + 6) // 7)]
            for n in range(H)
        ]
        st = new_state(cfg, seed, market.rack_ladder(cfg, seed))
        self.state = st
        # Contracted groups are on the books before the warm-up (a block already inside its
        # cut-off is cut at once, pickup known).
        for block in events.contracted_blocks(cfg):
            events.add_block(st, cfg, block, 0)
        # Warm-up: days -90..-1, bookings and cancellations only, at the rack ladder and the
        # starting marketing budget (steady-state adstock).
        mult = demand.start_lift(cfg)
        for t in range(-WARMUP_DAYS, 0):
            self._book(t, mult)
            reservations.process_cancellations(st, t)
        events.generate_events(st, cfg, seed, 0)

    # ------------------------------------------------------------------ helpers

    @property
    def done(self) -> bool:
        return self.state.day >= self.horizon

    @property
    def total_profit(self) -> float:
        return sum(led.profit for led in self.state.ledger)

    def _check_open(self) -> None:
        if self.done:
            raise DecisionError("the season is over")

    def _book(self, day: int, mkt_mult: float) -> tuple[dict[str, int], int]:
        """Step 1: every shopper of `day`. Returns (shoppers per segment, bookings made)."""
        st, cfg, seed = self.state, self.cfg, self.seed
        shoppers = dict.fromkeys(SEGMENTS, 0)
        n_booked = 0
        sell = self._sellable()  # no room changes status while shoppers book
        for night in range(max(day, 0), cfg.horizon_days):
            counts = {}
            for seg in SEGMENTS:
                if night - day > cfg.params.segments[seg].lead_max:
                    counts[seg] = 0
                    continue
                c = demand.shopper_count(cfg, seed, seg, night, day, mkt_mult)
                counts[seg] = c
                if c:
                    shoppers[seg] += c
                    st.requests.setdefault((night, day, seg), [0, 0])[0] += c
            for idx in range(max(counts.values())):
                for seg in SEGMENTS:
                    if idx < counts[seg] and reservations.try_book(
                        st, cfg, seed, seg, night, day, idx, sell
                    ):
                        n_booked += 1
        return shoppers, n_booked

    def _assign_rooms(self, night: int, seated: list[Booking]) -> list[Room]:
        """Give each seated guest an in-service room of its seated type (a judgment): rooms in id
        order, rotated by the night so wear spreads over the inventory; guests in booking-id order.
        Records the room's condition on the booking; returns the occupied rooms."""
        occupied: list[Room] = []
        for t in self.cfg.rooms:
            avail = sorted(
                (r for r in self.state.rooms if r.room_type == t and r.status == IN_SERVICE),
                key=lambda r: r.id,
            )
            guests_t = sorted((b for b in seated if b.seated_type == t), key=lambda b: b.id)
            if not avail:
                continue
            k = night % len(avail)
            for i, b in enumerate(guests_t):
                room = avail[(k + i) % len(avail)]
                b.conditions.append(room.condition)
                occupied.append(room)
        return occupied

    def _comp_mean(self, b: Booking) -> float:
        """Mean comp rate over the nights the guest stayed, as the market saw it at booking."""
        nights = [n for n in range(b.arrival, b.last_night + 1) if n not in b.walked_nights]
        nights = nights or list(range(b.arrival, b.last_night + 1))
        rates = [market.comp_rate(self.cfg, self.seed, n, b.booked_day) for n in nights]
        return sum(rates) / len(rates)

    def _stayed(self, b: Booking) -> bool:
        return bool(b.conditions)

    # ---------------------------------------------------------------- decisions

    def set_prices(self, changes: list[dict[str, Any]]) -> dict[str, Any]:
        """BAR per night range: [{from_night, to_night, bar}], all or nothing."""
        parsed = self.check_prices(changes)
        for a, b, bar in parsed:
            for n in range(a, b + 1):
                self.state.bar[n] = bar
        diff = self.cfg.premium_differential
        return {
            "changes": [
                {"from_night": a, "to_night": b, "bar": bar, "premium": round(bar + diff, 2)}
                for a, b, bar in parsed
            ]
        }

    def check_prices(self, changes: object) -> list[tuple[int, int, float]]:
        """Validate a `set_prices` batch without changing anything: the parsed (from, to, bar)
        entries, or `DecisionError` with one error per bad entry (then overlaps)."""
        self._check_open()
        lo, hi = price_bounds(self.cfg)

        def one(entry: dict[str, Any]) -> tuple[int, int, float]:
            a, b = night_range(entry, self.state.day, self.horizon - 1)
            if "bar" not in entry:
                raise DecisionError("missing bar")
            bar = as_number("bar", entry["bar"])
            if not lo <= bar <= hi:
                raise DecisionError(f"bar must be between {lo:g} and {hi:g}, got {bar:g}")
            return a, b, round(bar, 2)

        return self._validate_batch(changes, one)

    def set_overbooking(self, changes: list[dict[str, Any]]) -> dict[str, Any]:
        """Hotel-wide overbooking limit per night range: [{from_night, to_night, rooms}]."""
        parsed = self.check_overbooking(changes)
        for a, b, rooms in parsed:
            for n in range(a, b + 1):
                self.state.overbook[n] = rooms
        return {
            "changes": [{"from_night": a, "to_night": b, "rooms": r} for a, b, r in parsed],
        }

    def check_overbooking(self, changes: object) -> list[tuple[int, int, int]]:
        """Validate a `set_overbooking` batch without changing anything (as `check_prices`)."""
        self._check_open()
        cap = overbook_cap(self.cfg)

        def one(entry: dict[str, Any]) -> tuple[int, int, int]:
            a, b = night_range(entry, self.state.day, self.horizon - 1)
            if "rooms" not in entry:
                raise DecisionError("missing rooms")
            rooms = as_int("rooms", entry["rooms"])
            if not 0 <= rooms <= cap:
                frac = self.cfg.params.overbook_cap_frac
                raise DecisionError(
                    f"rooms must be 0..{cap} ({100 * frac:g} % of rooms), got {rooms}"
                )
            return a, b, rooms

        return self._validate_batch(changes, one)

    def _validate_batch(self, changes: object, one: Any) -> list[Any]:
        if not isinstance(changes, list) or not changes:
            raise DecisionError("changes must be a non-empty list")
        parsed, errors = [], []
        for i, entry in enumerate(changes):
            try:
                parsed.append(one(entry))
            except DecisionError as e:
                errors.append(f"change {i}: {e.message}")
        if not errors:
            errors = no_overlap([(p[0], p[1]) for p in parsed])
        if errors:
            raise DecisionError("; ".join(errors), errors)
        return parsed

    def set_headcount(self, department: str, approved: int) -> dict[str, Any]:
        """The approved FTE headcount of one department (a standing target)."""
        self._check_open()
        if department not in DEPARTMENTS:
            raise DecisionError(
                f"department must be one of {list(DEPARTMENTS)}, got {department!r}"
            )
        n = as_int("approved", approved)
        mx = headcount_max(self.cfg)
        if not 0 <= n <= mx:
            raise DecisionError(f"approved must be 0..{mx}, got {n}")
        out = labour.set_approved(self.state, self.cfg, department, n, self.state.day)
        d = self.state.departments[department]
        return {
            "department": department,
            "approved": d.approved,
            "filled": d.filled,
            "pending": sorted(d.pending),
            **out,
        }

    def set_marketing_budget(self, daily_amount: float) -> dict[str, Any]:
        self._check_open()
        v = as_number("daily_amount", daily_amount)
        mx = marketing_max(self.cfg)
        if not 0 <= v <= mx:
            raise DecisionError(f"daily_amount must be 0..{mx:g}, got {v:g}")
        self.state.marketing_budget = round(v, 2)
        return {"daily_amount": self.state.marketing_budget}

    def respond_to_event(
        self, event_id: str, option: str, amount: float | None = None
    ) -> dict[str, Any]:
        self._check_open()
        ev = next((e for e in self.state.events if e.id == event_id), None)
        if ev is None:
            raise DecisionError(f"no inbox item {event_id!r}")
        if not ev.options:
            raise DecisionError(f"{event_id} is information only; it needs no answer")
        msg = events.respond(self.state, self.cfg, ev, option, amount)
        return {"event_id": ev.id, "status": ev.status, "message": msg}

    # ------------------------------------------------------------------ day loop

    def end_day(self) -> DayResult:
        self._check_open()
        st, cfg, seed, p = self.state, self.cfg, self.seed, self.cfg.params
        d = st.day
        last_day = d == self.horizon - 1
        st.today_ledger()  # every day has a ledger, even an empty one

        # 1. Booking requests made today.
        shoppers, n_booked = self._book(d, self._mkt_mult(d))

        # 2. Cancellations due today.
        n_cancelled = len(reservations.process_cancellations(st, d))

        # 3. Group cut-offs (attrition fees posted inside).
        events.group_cutoffs(st, cfg, d)

        # 4. Night d: no-shows, seating (upgrades, walks), revenue.
        n_noshow = 0
        for b in st.bookings:
            if b.arrival == d and b.status == "booked" and b.no_show:
                reservations.release_booking(st, b, "no_show")
                n_noshow += 1
        seat = reservations.seat_night(st, cfg, seed, d)
        by_id = {b.id: b for b in st.bookings}
        for bid in seat["walked_ids"]:
            st.stays.append(guests.walk_record(by_id[bid], d, p))
        seated = [by_id[bid] for bid in seat["seated_ids"]]
        prev = {b.id for b in seated if self._slept(b, d - 1)}
        room_revenue = 0.0
        blocks = {g.id: g for g in st.groups}
        for b in seated:
            if b.status == "booked":
                b.status = "in_house"
            room_revenue += reservations.post_night_revenue(st, cfg, b, d)
            if b.group_id is not None:
                anc = blocks[b.group_id].ancillary * cfg.ancillary_margin
                if anc:
                    st.post("ancillary", anc)
        occupied_rooms = self._assign_rooms(d, seated)
        arrivals = sum(1 for b in seated if b.id not in prev)
        stayovers = len(seated) - arrivals

        # 5. Departures this morning: stay records, survey.
        departed: list[int] = []
        n_dep_rooms = 0
        new_records = [r for r in st.stays if r.day == d and r.reason == "walk"]
        for b in st.bookings:
            if b.departure_day == d and b.status in ("booked", "in_house"):
                b.status = "departed"  # past nights only: the on-books index is left as history
                if self._slept(b, d - 1):
                    n_dep_rooms += 1
                if self._stayed(b):
                    rec = guests.stay_record(b, cfg, d, self._comp_mean(b))
                    st.stays.append(rec)
                    new_records.append(rec)
                    departed.append(b.id)
        st.survey.extend(guests.survey_responses(new_records, seed, d, p))

        # 6. Labour, PM, repairs, wear, breakdowns.
        repair_h = room_ops.repair_hours_due(st, p)
        work = labour.work_shifts(cfg, n_dep_rooms, stayovers, arrivals, repair_h)
        cap = {k: labour.capacity_shifts(st.departments[k].filled) for k in DEPARTMENTS}
        pm_avail = labour.pm_shifts_available(work["maintenance"], cap["maintenance"])
        visits = room_ops.apply_pm(st, d, pm_avail, p)
        done = dict(work)  # work done = mandatory work + PM (NightStats keeps the mandatory part)
        done["maintenance"] += room_ops.pm_hours_used(visits, p) / labour.SHIFT_HOURS
        premium: dict[str, float] = {}
        for k in DEPARTMENTS:
            cost, premium[k] = labour.labour_cost(done[k], cap[k], st.departments[k].wage_hourly, p)
            st.post("wages", cost)
        room_ops.apply_repairs(st, p)
        for room in occupied_rooms:
            room_ops.wear(room, p)
        broken = room_ops.daily_breakdowns(st, cfg, seed, d)

        # 7. Quits (HR backfills), then tomorrow's starters.
        labour.daily_quits(st, cfg, seed, d)
        labour.start_hires(st, d + 1)

        # 8. Events: close what was due today, then tomorrow morning's inbox.
        events.expire_events(st, cfg, d + 1, False)
        if not last_day:
            events.generate_events(st, cfg, seed, d + 1, departed)

        # 9. Marketing, fixed and variable costs; the ledger closes.
        spend = st.marketing_budget
        if spend:
            st.post("marketing", spend)
        st.adstock.append(spend)
        st.post("fixed_costs", cfg.fixed_cost_per_day)
        if seated:
            st.post("variable_costs", len(seated) * p.variable_cost)
        profit = st.today_ledger().profit
        st.night_stats.append(
            NightStats(
                day=d,
                occupied=dict(seat["occupied"]),
                arrivals=arrivals,
                departures=n_dep_rooms,
                stayovers=stayovers,
                walked=seat["walked"],
                upgraded=seat["upgraded"],
                no_shows=n_noshow,
                cancellations=n_cancelled,
                bookings=n_booked,
                shoppers=shoppers,
                room_revenue=room_revenue,
                comp_rate=market.comp_rate(cfg, seed, d, d),
                comp_occupancy=market.comp_occupancy(cfg, seed, d),
                work=work,
                capacity=cap,
                premium_hours=premium,
                out_of_order=sum(1 for r in st.rooms if r.status != IN_SERVICE),
                pm_overdue=room_ops.pm_overdue_all(st, d, p),
                breakdowns=len(broken),
                pm_visits=visits,
            )
        )

        # 10. Next morning; the season's end.
        st.day += 1
        room_ops.return_repaired(st)
        if last_day:
            events.expire_events(st, cfg, st.day, True)
            for b in st.bookings:
                if b.status == "in_house" and self._stayed(b):
                    st.stays.append(guests.stay_record(b, cfg, d, self._comp_mean(b)))
            self.terminal_value = guests.guest_terminal(cfg, st.stays) + self.rooms_terminal()
        return DayResult(profit, self.terminal_value if last_day else 0.0, last_day)

    def rooms_terminal(self) -> float:
        """-(PM-overdue rooms now - at the start) x one PM visit at the straight-time wage."""
        p = self.cfg.params
        now = room_ops.pm_overdue_all(self.state, self.state.day, p)
        delta = now - self.state.counters["pm_overdue_start"]
        return -delta * p.pm_hours * self.state.departments["maintenance"].wage_hourly

    @staticmethod
    def _slept(b: Booking, night: int) -> bool:
        """Did the booking sleep here on `night` (seated, not walked, not a no-show)?"""
        return (
            b.status in ("in_house", "departed")
            and b.arrival <= night <= b.last_night
            and night not in b.walked_nights
        )
