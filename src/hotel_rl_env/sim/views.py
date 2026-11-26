"""Read-only views of the simulation: what each lookup tool reads, the briefing (flash report), the
hotel facts, the current settings, conversion, and the oracle's view.

Views are pure: they never mutate state and never draw randomness (the forecast-error table is
precomputed in `Simulation.__init__`), and they return fresh JSON-able dicts with string keys.
`Simulation` inherits them; `engine.py` holds only the rules.
"""

from __future__ import annotations

import copy
import datetime
import math
from typing import Any

from hotel_rl_env.config import DEPARTMENTS, SEGMENTS, ScenarioConfig
from hotel_rl_env.sim import demand, guests, history, labour, market, reservations, rooms
from hotel_rl_env.sim.checks import (
    DecisionError,
    as_int,
    headcount_max,
    marketing_max,
    overbook_cap,
    price_bounds,
)
from hotel_rl_env.sim.events import EVENT_SPECS
from hotel_rl_env.sim.state import ACTIVE_BOOKINGS, IN_SERVICE, Booking, Event, HotelState

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
SEGMENTS_ALL = (*SEGMENTS, "group")
COMP_LAG_DAYS = 7  # comp-set occupancy indices arrive a week behind (STR)
NEED_NIGHTS = 21  # get_operations: need over the next 21 nights
RECENT_DAYS = 14  # recent mean of repair work for the maintenance need
MAINT_NEED_MIN_NIGHTS = 7  # fewer closed nights: the maintenance need is last season's repair mean
PREMIUM_DAYS = 7
INFO_DAYS = 3  # market news stays in the inbox's info list for 3 days


FORECAST_BASIS = (
    "assumes the starting marketing budget; independent of our prices and of changes to marketing"
)


def _money(x: float) -> float:
    return round(float(x), 2) + 0.0


def _ratio(a: float, b: float, nd: int = 4) -> float | None:
    return round(a / b, nd) if b else None


def _str_keys(x: Any) -> Any:
    """Deep copy with every dict key turned into a string (lossless JSON round trip)."""
    if isinstance(x, dict):
        return {str(k): _str_keys(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_str_keys(v) for v in x]
    return copy.deepcopy(x)


class SimulationViews:
    """The read-only half of `Simulation`."""

    cfg: ScenarioConfig
    seed: int
    state: HotelState
    with_history: bool
    _fc_error: list[list[float]]

    @property
    def horizon(self) -> int:
        return self.cfg.horizon_days

    # ------------------------------------------------------------------ shared helpers

    def _last_season(self) -> dict[str, Any] | None:
        return history.last_season(self.cfg, self.seed) if self.with_history else None

    def _weekday(self, night: int) -> str:
        return WEEKDAYS[self.cfg.weekday(night)]

    def date_of(self, day: int) -> str | None:
        """'6 Nov 2026' for a scenario with a start date, else None (display only)."""
        if self.cfg.start_date is None:
            return None
        d = self.cfg.start_date + datetime.timedelta(days=day)
        return f"{d.day} {d:%b %Y}"

    def _range(self, a: object, b: object, lo: int, hi: int, what: str) -> range:
        """Inclusive [a, b] clipped to [lo, hi]; reversed or empty ranges are rejected."""
        x, y = as_int(f"from_{what}", a), as_int(f"to_{what}", b)
        if x > y:
            raise DecisionError(f"from_{what} {x} is after to_{what} {y}")
        x, y = max(x, lo), min(y, hi)
        if x > y:
            raise DecisionError(f"no {what}s in {lo}..{hi} within the range asked")
        return range(x, y + 1)

    def _mkt_mult(self, day: int) -> float:
        """Leisure demand multiplier on `day` from the spend history, with the starting budget
        assumed for the pre-season days (so day 0 starts at its steady state)."""
        days = demand.PRESEASON_SPEND_DAYS
        hist = [self.cfg.start_marketing] * days + self.state.adstock
        return demand.marketing_mult(self.cfg, hist, day + days)

    def _sellable(self) -> dict[str, int]:
        return {t: reservations.sellable(self.state, t) for t in self.cfg.rooms}

    def _on_books(self, nights: range, asof: tuple[int, ...] = ()) -> dict[int, dict[str, Any]]:
        """On the books per night and segment now (active, not walked), plus the total as of the
        morning of each day in `asof` (for pickup): booked before that day and not yet
        cancelled, a no-show or departed by then. One pass over the bookings."""
        out: dict[int, dict[str, Any]] = {
            n: {"now": dict.fromkeys(SEGMENTS_ALL, 0), "asof": dict.fromkeys(asof, 0)}
            for n in nights
        }
        if not nights:
            return out
        lo, hi = nights[0], nights[-1]
        for b in self.state.bookings:
            if b.last_night < lo or b.arrival > hi:
                continue
            ended = _ended(b)
            for n in range(max(b.arrival, lo), min(b.last_night, hi) + 1):
                if b.status in ACTIVE_BOOKINGS and n not in b.walked_nights:
                    out[n]["now"][b.segment] += 1
                for t in asof:
                    if b.booked_day < t and (ended is None or ended >= t):
                        out[n]["asof"][t] += 1
        return out

    def _forecast(self, nights: range) -> dict[int, dict[str, float]]:
        """Unconstrained demand forecast, as the hotel sees it today.

        demand(n) = on-books(n) + uncut block rooms(n) + to_come(n), where
            to_come(n) = sum over arrival nights a in [today, n] and transient segments s of
                F_s(a) x M_s(a) x S x P_s(LOS >= n - a + 1),
            F_s(a) = base_shoppers_s x known event index (hotel's knowledge today) x dow_s(a)
                     x the forecast-error multiplier (table, redrawn weekly)
                     x, for leisure, the starting budget's steady-state lift (`start_lift`),
            M_s(a) = the lead-time mass still to come, sum of lead_pmf_s over leads
                     0..min(a - today, lead_max),
            S      = the inside (booking) share at market price, 1 - outside_share_at_market,
            P_s    = the geometric length-of-stay survival, (1 - 1/los_mean_s) ** (n - a).
        The lift is a scenario constant, so the forecast is independent of our prices and of the
        agent's marketing decisions; occupancy = demand / rooms in service today.
        """
        st, cfg = self.state, self.cfg
        t = st.day
        if not nights:
            return {}
        inside = 1.0 - cfg.params.outside_share_at_market
        lift = {s: demand.start_lift(cfg) if s == "leisure" else 1.0 for s in SEGMENTS}
        arr: dict[int, dict[str, float]] = {}
        for a in range(t, nights[-1] + 1):
            known = market.known_event_index(cfg, a, t, "hotel") * self._fc_error[a][t // 7]
            wd = cfg.weekday(a)
            arr[a] = {}
            for s in SEGMENTS:
                seg = cfg.segment(s)
                pmf = demand.lead_pmf(seg)
                mass = sum(pmf[: min(a - t, seg.lead_max) + 1])
                arr[a][s] = cfg.base_shoppers[s] * known * seg.dow[wd] * mass * inside * lift[s]
        books = self._on_books(nights)
        rooms_in_service = sum(self._sellable().values())
        out = {}
        for n in nights:
            to_come = 0.0
            for s in SEGMENTS:
                q = 1.0 - 1.0 / cfg.segment(s).los_mean
                for a in range(t, n + 1):
                    to_come += arr[a][s] * (q ** (n - a) if q > 0 else float(a == n))
            held = sum(books[n]["now"].values()) + reservations.block_rooms(st, n)
            dem = held + to_come
            out[n] = {
                "demand": dem,
                "to_come": to_come,
                "occupancy": dem / rooms_in_service if rooms_in_service else 0.0,
            }
        return out

    # ------------------------------------------------------------------ get_forecast

    def view_forecast(self, from_night: int, to_night: int) -> dict[str, Any]:
        """Per night (today on, clipped to the season): prices, the rate shop, on the books by
        segment, group blocks, pickup over 1 and 7 days, the same night last year, the
        unconstrained forecast (see `_forecast`) and its typical error, the overbooking limit."""
        st, cfg, seed = self.state, self.cfg, self.seed
        nights = self._range(from_night, to_night, st.day, self.horizon - 1, "night")
        t = st.day
        books = self._on_books(nights, (t - 1, t - 7))
        fc = self._forecast(nights)
        last = self._last_season()
        diff = cfg.premium_differential
        rows = []
        for n in nights:
            now = sum(books[n]["now"].values())
            ly = last["nights"][n] if last else None
            rows.append(
                {
                    "night": n,
                    "weekday": self._weekday(n),
                    "bar": _money(st.bar[n]),
                    "premium": _money(st.bar[n] + diff),
                    "comp_rate": _money(market.comp_rate(cfg, seed, n, t)),
                    "comps_sold_out": market.comps_sold_out(cfg, n, t),
                    "on_books": dict(books[n]["now"]),
                    "on_books_total": now,
                    "group_block_rooms": reservations.block_rooms(st, n),
                    "pickup_1d": now - books[n]["asof"][t - 1],
                    "pickup_7d": now - books[n]["asof"][t - 7],
                    "last_year": (
                        {"occupancy": ly["occupancy"], "adr": ly["adr"]} if ly is not None else None
                    ),
                    "forecast_demand": round(fc[n]["demand"], 1),
                    "forecast_to_come": round(fc[n]["to_come"], 1),
                    "forecast_occupancy": round(fc[n]["occupancy"], 3),
                    "overbook_limit": st.overbook[n],
                }
            )
        return {
            "day": t,
            "rooms_in_service": self._sellable(),
            "forecast_error_pct": round(100 * cfg.params.forecast_error_sd),
            "forecast_basis": FORECAST_BASIS,
            "nights": rows,
        }

    # ------------------------------------------------------------------ get_performance

    def _requests_by_day(self) -> dict[int, dict[str, list[int]]]:
        out: dict[int, dict[str, list[int]]] = {}
        for (_n, day, seg), (sh, bk) in self.state.requests.items():
            row = out.setdefault(day, {s: [0, 0] for s in SEGMENTS})
            row[seg][0] += sh
            row[seg][1] += bk
        return out

    def _survey_summary(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        comments: dict[str, int] = {}
        for r in rows:
            comments[r["comment"]] = comments.get(r["comment"], 0) + 1
        means: dict[str, float | None] = dict.fromkeys(guests.SURVEY_KEYS)
        means.update(guests.survey_means(rows) or {})
        return {
            "responses": n,
            **means,
            "comments": dict(sorted(comments.items(), key=lambda kv: (-kv[1], kv[0]))),
        }

    def view_performance(self, days: int) -> dict[str, Any]:
        """Past nights (the last `days` closed days): occupancy, ADR, RevPAR; comp occupancy and
        MPI/ARI/RGI a week behind; revenue and cost lines; shoppers, bookings and conversion by
        segment (requests made that day); cancellations, no-shows, walks; survey averages. Plus
        the last-season report."""
        st, cfg = self.state, self.cfg
        k = as_int("days", days)
        if k < 1:
            raise DecisionError(f"days must be at least 1, got {k}")
        total = cfg.total_rooms
        ledgers = {led.day: led for led in st.ledger}
        reqs = self._requests_by_day()
        rows = []
        for ns in st.night_stats[-k:]:
            n = ns.day
            occ = sum(ns.occupied.values())
            occ_pct = occ / total
            adr = ns.room_revenue / occ if occ else 0.0
            revpar = ns.room_revenue / total
            comp = None
            if n <= st.day - COMP_LAG_DAYS:
                c_occ = ns.comp_occupancy
                comp = {
                    "comp_occupancy": round(c_occ, 3),
                    "comp_adr": _money(ns.comp_rate),
                    "mpi": _ratio(occ_pct, c_occ, 3),
                    "ari": _ratio(adr, ns.comp_rate, 3),
                    "rgi": _ratio(revpar, c_occ * ns.comp_rate, 3),
                }
            led = ledgers[n]
            conv = {
                s: {
                    "shoppers": sh,
                    "bookings": bk,
                    "conversion": _ratio(bk, sh, 4),
                }
                for s, (sh, bk) in reqs.get(n, {s: [0, 0] for s in SEGMENTS}).items()
            }
            rows.append(
                {
                    "night": n,
                    "weekday": self._weekday(n),
                    "occupancy": round(occ_pct, 3),
                    "rooms_sold": occ,
                    "adr": _money(adr),
                    "revpar": _money(revpar),
                    "comp": comp,
                    "lines": {kk: _money(v) for kk, v in sorted(led.lines.items())},
                    "revenue": _money(led.revenue),
                    "costs": _money(led.costs),
                    "profit": _money(led.profit),
                    "conversion": conv,
                    "cancellations": ns.cancellations,
                    "no_shows": ns.no_shows,
                    "walks": ns.walked,
                    "upgrades": ns.upgraded,
                    "survey": self._survey_summary([r for r in st.survey if r["day"] == n]),
                }
            )
        closed = [led for led in st.ledger if led.day < st.day]
        return {
            "day": st.day,
            "nights": rows,
            "season_to_date": {
                "revenue": _money(sum(led.revenue for led in closed)),
                "costs": _money(sum(led.costs for led in closed)),
                "profit": _money(sum(led.profit for led in closed)),
            },
            "last_season": self._last_season(),
        }

    # ------------------------------------------------------------------ get_operations

    def _expected_need(self, nights: range) -> dict[int, dict[str, float]]:
        """Mandatory work per night in shifts, from the forecast: occupied = min(forecast demand,
        rooms in service); arrivals = departures = occupied / mean stay; stayovers = the rest.
        Maintenance = the recent mean of maintenance work, the coverage floor plus repairs (PM
        excluded; see `pm_shifts_to_stay_current`); until `MAINT_NEED_MIN_NIGHTS` nights have
        closed, last season's mean (an
        empty or week-old record would read as no work).
        """
        cfg, st = self.cfg, self.state
        fc = self._forecast(nights)
        rooms = sum(self._sellable().values())
        los = guests.mean_los(cfg)
        recent = [ns.work["maintenance"] for ns in st.night_stats[-RECENT_DAYS:]]
        repair = sum(recent) / len(recent) if recent else 0.0
        last = self._last_season()
        if len(st.night_stats) < MAINT_NEED_MIN_NIGHTS and last is not None:
            repair = float(last["maintenance"]["repair_shifts_per_day"])
        out = {}
        for n in nights:
            occ = min(fc[n]["demand"], rooms)
            arr = occ / los
            w = labour.work_shifts(cfg, arr, occ - arr, arr, 0.0)
            w["maintenance"] = repair
            out[n] = w
        return out

    def view_operations(self) -> dict[str, Any]:
        """Per department: approved, filled and pending headcount (start days), capacity, need over
        the next 21 nights (on the books plus forecast), premium hours over the last 7 days. Rooms:
        out of order with expected return, open work orders, PM overdue."""
        st, cfg, p = self.state, self.cfg, self.cfg.params
        t = st.day
        nights = range(t, min(t + NEED_NIGHTS, self.horizon))
        need = self._expected_need(nights) if nights else {}
        recent = st.night_stats[-PREMIUM_DAYS:]
        depts = {}
        for k in DEPARTMENTS:
            d = st.departments[k]
            per_night = [round(need[n][k], 2) for n in nights]
            prem_h = sum(ns.premium_hours[k] for ns in recent)
            depts[k] = {
                "approved": d.approved,
                "filled": d.filled,
                "pending_start_days": sorted(d.pending),
                "capacity_shifts_per_day": round(labour.capacity_shifts(d.filled), 2),
                "need_shifts_by_night": {str(n): v for n, v in zip(nights, per_night, strict=True)},
                "need_mean_fte": (
                    round(sum(per_night) / len(per_night) / labour.SHIFTS_PER_FTE_DAY, 2)
                    if per_night
                    else None
                ),
                "need_peak_fte": (
                    round(max(per_night) / labour.SHIFTS_PER_FTE_DAY, 2) if per_night else None
                ),
                "premium_hours_7d": round(prem_h, 1),
                "premium_cost_7d": _money(prem_h * d.wage_hourly * p.premium_rate),
                "wage_hourly": d.wage_hourly,
            }
        depts["maintenance"]["pm_shifts_to_stay_current"] = round(
            cfg.total_rooms / p.pm_overdue_days * p.pm_hours / labour.SHIFT_HOURS, 2
        )
        ooo = []
        for r in sorted(st.rooms, key=lambda r: r.id):
            if r.status == IN_SERVICE:
                continue
            # between days every broken room is out of order: `return_repaired` closes the day
            back = t + max(1, math.ceil(r.repair_hours_left / p.repair_hours_per_day))
            ooo.append(
                {
                    "room": r.id,
                    "room_type": r.room_type,
                    "tier": r.tier,
                    "repair_hours_left": round(r.repair_hours_left, 1),
                    "expected_return_day": back,
                }
            )
        return {
            "day": t,
            "departments": depts,
            "rooms": {
                "in_service": self._sellable(),
                "out_of_order": ooo,
                "open_work_orders": len(ooo),
                "pm_overdue": rooms.pm_overdue_all(st, t, p),
                "pm_overdue_days": p.pm_overdue_days,
                "pm_overdue_at_start": st.counters["pm_overdue_start"],
            },
        }

    # ------------------------------------------------------------------ read_inbox

    def _answer_by(self, ev: Event) -> int:
        """Last day the item can be answered (the engine closes it at the end of that day)."""
        return min(ev.deadline_day - 1, self.horizon - 1)

    def event_example(self, ev: Event) -> dict[str, Any]:
        """The item's ready-to-copy `respond_to_event` arguments, valid now: 'accept' for a group
        whose block fits (else 'decline', since an accept would be rejected), 'apologize' for a
        complaint. The inbox and the tool layer's rejection examples both use this."""
        if ev.type == "group_request":
            fits = all(
                reservations.capacity_left(
                    self.state, self.cfg, int(n), "standard", use_limit=False
                )
                >= r
                for n, r in ev.params["nights"].items()
            )
            return {"event_id": ev.id, "option": "accept" if fits else "decline"}
        if ev.type == "complaint":
            return {"event_id": ev.id, "option": "apologize"}
        return {"event_id": ev.id, "option": ev.options[0]}

    def _event_view(self, ev: Event) -> dict[str, Any]:
        example = self.event_example(ev)
        return {
            "id": ev.id,
            "type": ev.type,
            "text": ev.text,
            "options": list(ev.options),
            "default_option": ev.default_option,
            "created_day": ev.created_day,
            "answer_by_day": self._answer_by(ev),
            "params": _str_keys(ev.params),
            "example": {"tool": "respond_to_event", "args": example},
        }

    def awaiting(self) -> list[Event]:
        """Open items that need an answer (market news needs none)."""
        return [ev for ev in self.state.events if ev.status == "open" and ev.options]

    def view_inbox(self) -> dict[str, Any]:
        st = self.state
        return {
            "day": st.day,
            "open": [self._event_view(ev) for ev in self.awaiting()],
            "info": [
                {"id": ev.id, "type": ev.type, "text": ev.text, "created_day": ev.created_day}
                for ev in st.events
                if not EVENT_SPECS[ev.type].options and ev.created_day >= st.day - INFO_DAYS
            ],
        }

    # ------------------------------------------------------------------ the flash report

    def _pace(self, nights: range, last: dict[str, Any] | None) -> dict[str, Any]:
        t = self.state.day
        books = self._on_books(nights)
        now = sum(sum(books[n]["now"].values()) for n in nights)
        ly = None
        if last is not None:
            ly = 0
            for n in nights:
                row = last["nights"][n]["on_books_by_lead"]
                ly += row[min(n - t, len(row) - 1)]
        return {"nights": len(nights), "on_books": now, "last_year_same_lead": ly}

    def view_briefing(self) -> dict[str, Any]:
        """The flash report's data."""
        st, cfg, p = self.state, self.cfg, self.cfg.params
        t = st.day
        last = self._last_season()
        yesterday = None
        if st.night_stats:
            ns = st.night_stats[-1]
            led = next(led for led in st.ledger if led.day == ns.day)
            occ = sum(ns.occupied.values())
            ly = last["nights"][ns.day] if last else None
            staffing = {}
            for k in DEPARTMENTS:
                wage = st.departments[k].wage_hourly
                staffing[k] = {
                    "work_shifts": round(ns.work[k], 2),
                    "capacity_shifts": round(ns.capacity[k], 2),
                    "premium_hours": round(ns.premium_hours[k], 1),
                    "premium_cost": _money(ns.premium_hours[k] * wage * p.premium_rate),
                }
            staffing["maintenance"]["pm_visits"] = ns.pm_visits
            adr = ns.room_revenue / occ if occ else 0.0
            yesterday = {
                "night": ns.day,
                "occupancy": round(occ / cfg.total_rooms, 3),
                "adr": _money(adr),
                "revpar": _money(ns.room_revenue / cfg.total_rooms),
                "last_year": (
                    {
                        "occupancy": ly["occupancy"],
                        "adr": ly["adr"],
                        "revpar": _money(ly["occupancy"] * ly["adr"]),
                    }
                    if ly
                    else None
                ),
                "comp_rate": _money(ns.comp_rate),
                "lines": {k: _money(v) for k, v in sorted(led.lines.items())},
                "revenue": _money(led.revenue),
                "costs": _money(led.costs),
                "profit": _money(led.profit),
                "cancellations": ns.cancellations,
                "no_shows": ns.no_shows,
                "walks": ns.walked,
                "walk_terminal_value": _money(
                    -ns.walked
                    * p.walk_weight
                    * (cfg.reference_score - p.walk_score)
                    * guests.guest_star_value(cfg)
                ),
                "upgrades": ns.upgraded,
                "staffing": staffing,
                "new_out_of_order": ns.breakdowns,
                "survey": self._survey_summary([r for r in st.survey if r["day"] == ns.day]),
            }
        arrivals = departures = stayovers = 0
        for b in st.bookings:
            if b.status == "booked" and b.arrival == t:
                arrivals += 1
            elif b.status == "in_house":
                if b.departure_day == t:
                    departures += 1
                elif b.last_night >= t:
                    stayovers += 1
        awaiting = self.awaiting()
        return {
            "day": t,
            "weekday": self._weekday(t) if t < self.horizon else None,
            "date": self.date_of(t) if t < self.horizon else None,
            "days_remaining": self.horizon - t,
            "yesterday": yesterday,
            "today": {"arrivals": arrivals, "departures": departures, "stayovers": stayovers},
            "out_of_order": sum(1 for r in st.rooms if r.status != IN_SERVICE),
            "pace": {
                "next_7": self._pace(range(t, min(t + 7, self.horizon)), last),
                "next_30": self._pace(range(t, min(t + 30, self.horizon)), last),
            },
            "inbox": {
                "new": [self._event_view(ev) for ev in awaiting if ev.created_day == t],
                "due_today": [ev.id for ev in awaiting if self._answer_by(ev) <= t],
                "due_tomorrow": [ev.id for ev in awaiting if self._answer_by(ev) == t + 1],
                "news": [ev.text for ev in st.events if not ev.options and ev.created_day == t],
                "open": len(awaiting),
            },
        }

    # ------------------------------------------------------------------ facts and settings

    def view_hotel_facts(self) -> dict[str, Any]:
        """The standing facts of the hotel and its rules."""
        st, cfg, p = self.state, self.cfg, self.cfg.params
        lo, hi = price_bounds(cfg)
        wage_m = p.wage_hourly["maintenance"]
        return {
            "name": cfg.name,
            "horizon_days": cfg.horizon_days,
            "start_weekday": WEEKDAYS[cfg.start_weekday],
            "start_date": self.date_of(0),
            "rooms": dict(cfg.rooms),
            "premium_differential": cfg.premium_differential,
            "bar_bounds": [lo, hi],
            "overbook_cap_rooms": overbook_cap(cfg),
            "marketing_max_daily": marketing_max(cfg),
            "headcount_max": headcount_max(cfg),
            "commission": {s: cfg.segment(s).commission for s in SEGMENTS},
            "tax": {
                "gst_threshold": p.gst_threshold,
                "gst_at_or_below": p.gst_low,
                "gst_above": p.gst_high,
            },
            "costs": {
                "variable_per_occupied_room_night": p.variable_cost,
                "fixed_per_day": cfg.fixed_cost_per_day,
                "walk_package": cfg.walk_package,
                "repair_tiers": {
                    k: {"share": v.share, "hours": v.hours, "parts": v.parts}
                    for k, v in p.repair_tiers.items()
                },
            },
            "labour_standards": {
                "clean_minutes_departure": p.clean_min_departure,
                "clean_minutes_stayover": p.clean_min_stayover,
                "front_desk_floor_shifts_per_day": p.fd_floor_shifts,
                "front_desk_minutes_per_arrival": p.fd_min_per_arrival,
                "floor_shifts_per_room": {
                    "housekeeping": p.hk_floor_per_room,
                    "front_desk": p.fd_floor_per_room,
                    "maintenance": p.maint_floor_per_room,
                },
                "repair_hours_per_day": p.repair_hours_per_day,
                "pm_hours_per_visit": p.pm_hours,
                "pm_overdue_days": p.pm_overdue_days,
            },
            "pay_rules": {
                "salary_monthly": dict(p.salary_monthly),  # cost to company per FTE
                "wage_hourly": {k: round(v, 2) for k, v in p.wage_hourly.items()},
                "fte": labour.FTE_TEXT,
                "shift_hours": labour.SHIFT_HOURS,
                "paid_floor": p.paid_floor,
                "premium_rate": p.premium_rate,
                "hire_lead_days": p.hire_lead_days,
                "recruit_cost": p.recruit_cost,
                "recruiting_charged": (
                    "at requisition; free if the hire would start after the season"
                ),
                "release_days_pay": p.release_days,
                "quits_annual": dict(p.quits_annual),
            },
            "groups": {
                "cutoff_days": p.group_cutoff_days,
                "attrition_allowance": p.group_attrition_allow,
                "attrition_damages": p.group_attrition_damages,
                "ancillary_margin": cfg.ancillary_margin,
            },
            "terminal": {
                "guest_star_value": _money(guests.guest_star_value(cfg)),
                "reference_score": cfg.reference_score,
                "walk_weight": p.walk_weight,
                "walk_score": p.walk_score,
                "complaint_weight": p.complaint_weight,
                "complaint_score": p.complaint_score,
                "pm_visit_cost": _money(p.pm_hours * wage_m),
                "score_weights": dict(p.score_weights),
            },
            "forecast_error_pct": round(100 * p.forecast_error_sd),
            "survey_response_rate": p.survey_response,
            "public_rating": round(guests.public_rating(cfg, st.stays), 2),
            "contracted_groups": [g.name for g in cfg.contracted_groups],
            "citywides": [{"name": c.name, "nights": list(c.nights)} for c in cfg.citywides],
        }

    def view_settings(self) -> dict[str, Any]:
        """Current settings: prices and overbooking per night, headcount, marketing,
        open commitments (group blocks with nights ahead, pending hires)."""
        st, cfg = self.state, self.cfg
        diff = cfg.premium_differential
        blocks = []
        for g in st.groups:
            if max(g.nights) < st.day:
                continue
            blocks.append(
                {
                    "id": g.id,
                    "nights": {str(n): r for n, r in sorted(g.nights.items())},
                    "rate": _money(g.rate),
                    "cutoff_day": g.cutoff_day,
                    "picked_up": (
                        {str(n): r for n, r in sorted(g.picked.items())}
                        if g.picked is not None
                        else None
                    ),
                    "contracted": g.contracted,
                }
            )
        return {
            "day": st.day,
            "bar": [_money(x) for x in st.bar],
            "premium": [_money(x + diff) for x in st.bar],
            "overbook": list(st.overbook),
            "headcount": {
                k: {
                    "approved": d.approved,
                    "filled": d.filled,
                    "pending_start_days": sorted(d.pending),
                }
                for k, d in st.departments.items()
            },
            "marketing_budget": _money(st.marketing_budget),
            "group_blocks": blocks,
        }

    def view_conversion(
        self, from_night: int, to_night: int, from_day: int, to_day: int
    ) -> dict[str, Any]:
        """Shoppers, bookings and conversion per segment for stay nights [from_night, to_night]
        from requests made on days [from_day, to_day] (all inclusive)."""
        a, b = as_int("from_night", from_night), as_int("to_night", to_night)
        c, d = as_int("from_day", from_day), as_int("to_day", to_day)
        if a > b or c > d:
            raise DecisionError("ranges must run forwards (from <= to)")
        out = {s: [0, 0] for s in SEGMENTS}
        for (n, day, seg), (sh, bk) in self.state.requests.items():
            if a <= n <= b and c <= day <= d:
                out[seg][0] += sh
                out[seg][1] += bk
        return {
            s: {"shoppers": sh, "bookings": bk, "conversion": _ratio(bk, sh, 4)}
            for s, (sh, bk) in out.items()
        }

    # ------------------------------------------------------------------ the oracle

    def oracle_view(self) -> dict[str, Any]:
        """Hidden truth (oracle only): true demand per night (true index; expected shoppers still
        to come per arrival night and segment at no marketing lift), shocks, beta per segment, the
        marketing curve, inbox hidden values, and the cancellation/late-wash rates."""
        st, cfg, seed, p = self.state, self.cfg, self.seed, self.cfg.params
        t = st.day
        nights = {}
        for n in range(t, self.horizon):
            nights[str(n)] = {
                "event_index": market.event_index(cfg, n),
                "true_index": market.true_index(cfg, n),
                "comp_rate_today": market.comp_rate(cfg, seed, n, t),
                "shoppers_to_come": {
                    s: sum(demand.shopper_mean(cfg, s, n, day) for day in range(t, n + 1))
                    for s in SEGMENTS
                },
            }
        inside = 1.0 - p.outside_share_at_market
        segs = {}
        for s in SEGMENTS:
            seg = cfg.segment(s)
            p_early, p_late = reservations.cancel_split(
                seg.cancel_overall, seg.late_wash, seg.no_show
            )
            segs[s] = {
                "beta": demand.beta_for_elasticity(seg.elasticity, inside),
                "elasticity": seg.elasticity,
                "premium_pref": seg.premium_pref,
                "cancel_overall": seg.cancel_overall,
                "late_wash": seg.late_wash,
                "no_show": seg.no_show,
                "p_early_cancel": p_early,
                "p_late_cancel": p_late,
            }
        return {
            "day": t,
            "nights": nights,
            "shocks": [s.model_dump(mode="json") for s in cfg.shocks],
            "segments": segs,
            "outside_share_at_market": p.outside_share_at_market,
            "marketing": {
                "max_lift": p.mkt_max_lift,
                "scale": demand.marketing_scale(cfg),
                "lag_days": p.mkt_lag_days,
                "adstock_decay": p.mkt_adstock_decay,
                "mult_today": self._mkt_mult(t),
                "spend_history": list(st.adstock),
            },
            "events": {ev.id: self._hidden(ev) for ev in self.awaiting()},
        }

    def _hidden(self, ev: Event) -> dict:
        """An open event's hidden values; a complaint adds its stay's own record (weight and
        score), which leaving it unresolved replaces with the complaint override."""
        out = _str_keys(ev.hidden)
        if ev.type == "complaint":
            rec = next(
                r
                for r in self.state.stays
                if r.booking_id == ev.params["booking_id"] and r.reason == "stay"
            )
            out.update(stay_weight=rec.weight, stay_score=rec.score)
        return out


def _ended(b: Booking) -> int | None:
    """The day `b` left the books (cancelled or no-show, during that day's end_day; it was still
    on the books that morning), or None."""
    if b.status == "cancelled":
        return b.cancel_day
    if b.status == "no_show":
        return b.arrival
    return None
