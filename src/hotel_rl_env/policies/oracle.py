"""The oracle baseline: the heuristic with the hooks that hidden
information improves replaced. Every override runs on hidden values (true demand, beta, the
marketing curve, inbox hidden values), but O-H is not a pure information gap: the overbooking
newsvendor credits the refill of late cancellations by true short-lead demand, a rule the
heuristic's late-wash overbooking lacks, and on the compression scenarios that lever is about
half of O-H. Its share is reported separately.

It reads `env.oracle_view()` (true event index per night including unannounced shocks, each
shock's market-knowledge day, beta and cancellation rates per segment, the marketing curve, the
hidden values of open inbox items) and the scenario config (the demand primitives behind it:
base shoppers, weekday factors, lead and stay distributions, refund thresholds). It still acts
only through tool calls. Two layers:

- `OracleDayContext` answers the context's demand reads (`demand`, `occupancy`, `need_shifts`)
  with the true values, so every inherited rule (the sold-out test for overbooking, the
  newsvendor headcount with its payback gate, the group capacity check, the marketing window)
  runs on them;
- `OraclePolicy` overrides the hooks hidden values improve: `target_bar` (the price grid on the
  true MNL demand), `overbook_target` (the newsvendor on the true wash a full house cannot
  refill), `marketing_target` (the true response curve), `group_worth`/`on_group_request` (the
  hidden pickup and maximum rate) and `on_complaint` (the hidden severity).

Everything else is the heuristic's, so this file is the whole of oracle minus heuristic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from hotel_rl_env.config import ROOM_TYPES, SEGMENTS, ScenarioConfig
from hotel_rl_env.env import HotelEnv
from hotel_rl_env.policies.heuristic import (
    PRICE_NIGHTS,
    SOLD_OUT_OCC,
    DayContext,
    HeuristicPolicy,
)
from hotel_rl_env.sim import demand, events, guests, labour
from hotel_rl_env.sim.reservations import cancel_split

# The oracle's constants (J).
ORACLE_PRICE_LO = 0.6  # price grid from 0.6x ...
ORACLE_PRICE_HI = 1.6  # ... to 1.6x tonight's comp rate
ORACLE_PRICE_STEPS = 40  # 40 steps (41 prices), whole rupees within the BAR bounds
ORACLE_MKT_DAYS = 7  # the marketing gain is averaged over the week of booking days after the lag
# An on-the-books booking more than 3 days out still faces the late wash and, on average, half
# of its segment's early-cancellation probability (it is half-way through its early window).
ORACLE_EARLY_LEFT = 0.5

_TYPES = frozenset({"standard", "premium"})


# ---------------------------------------------------------------------------- pure helpers


def _guest(cfg: ScenarioConfig, bar: float) -> tuple[float, float]:
    """Guest prices (GST included) of a standard and a premium night at `bar`."""
    return (
        demand.guest_price(cfg.params, bar),
        demand.guest_price(cfg.params, bar + cfg.premium_differential),
    )


def type_share(ctx: DayContext, room_type: str) -> float:
    """The room type's share of the rooms in service (0 when none is in service)."""
    total = sum(ctx.rooms_in_service.values())
    return ctx.rooms_in_service.get(room_type, 0) / total if total else 0.0


def price_grid(
    comp: float, bounds: tuple[float, float] | list[float], extra: tuple[float, ...] = ()
) -> list[float]:
    """Whole-rupee BARs on the 40-step grid from 0.6x to 1.6x `comp`, clipped to the bounds,
    plus each `extra` price inside the grid's span (the GST kinks), in order."""
    lo, hi = float(bounds[0]), float(bounds[1])
    out: list[float] = []
    for i in range(ORACLE_PRICE_STEPS + 1):
        x = ORACLE_PRICE_LO + (ORACLE_PRICE_HI - ORACLE_PRICE_LO) * i / ORACLE_PRICE_STEPS
        p = float(min(hi, max(lo, round(comp * x))))
        if not out or p != out[-1]:
            out.append(p)
    inside = {float(e) for e in extra if out[0] <= e <= out[-1]}
    return sorted(set(out) | inside) if inside else out


def newsvendor_overbook(lam: float, under: float, over: float, cap: int) -> int:
    """The overbooking limit: the largest k in [0, cap] with P(W >= k) >= over / (under + over),
    W ~ Poisson(lam) bookings of a full house that leave and are not resold. The k-th extra
    booking fills a room that would stand empty (gain `under`) when at least k leave, and walks
    a guest (cost `over`) otherwise. 0 when no k >= 1 meets the ratio."""
    if lam <= 0 or under <= 0 or cap <= 0:
        return 0
    ratio = over / (under + over)
    pmf = math.exp(-lam)
    below = 0.0  # P(W < k)
    k = 0
    while k < cap:
        below += pmf  # P(W < k + 1)
        pmf *= lam / (k + 1)
        if 1.0 - below < ratio - 1e-12:
            break
        k += 1
    return k


def marketing_spend(gain: float, max_lift: float, scale: float) -> float:
    """The steady daily spend x where the marginal margin is 1. Steady adstock equals the daily
    spend, so the multiplier is 1 + L (1 - exp(-x / s)) and gain x L / s x exp(-x / s) = 1 gives
    x = s ln(gain L / s); zero when the first rupee does not pay (or there is no lift)."""
    if max_lift <= 0 or scale <= 0 or gain <= 0:
        return 0.0
    z = gain * max_lift / scale
    return scale * math.log(z) if z > 1.0 else 0.0


# ---------------------------------------------------------------------------- the context


@dataclass
class _NightModel:
    """True transient demand for one night as a function of BAR.

    `regimes`: (comp rate the shoppers will see, {segment: shopper room-nights}, the same
    weighted by the chance the booking survives to arrival) per span of booking days between
    the market-knowledge days of the night's pending shocks. Shopper room-nights are the
    expected shoppers to come for this and earlier arrival nights, weighted by the chance their
    stay covers the night; they become bookings by the MNL inside share.
    `room`: the rooms still free for them (rooms in service minus the surviving books)."""

    regimes: list[tuple[float, dict[str, float], dict[str, float]]]
    room: float
    limit: int | None = None  # the overbooking limit (`OraclePolicy.overbook_limit`)
    best: tuple[float, float, float] | None = None  # (price, surviving demand, margin)


@dataclass
class OracleDayContext(DayContext):
    """The day's context plus the oracle view; demand and need reads return the true values."""

    oracle: dict = field(default_factory=dict)
    cfg: ScenarioConfig | None = None
    _models: dict[int, _NightModel] = field(default_factory=dict, repr=False)
    _to_come: dict[int, dict[str, float]] = field(default_factory=dict, repr=False)

    # ---- primitives

    @property
    def config(self) -> ScenarioConfig:
        assert self.cfg is not None
        return self.cfg

    def seg(self, s: str) -> dict:
        return self.oracle["segments"][s]

    def room_night_cost(self) -> float:
        """Cost of one more occupied room-night: the variable cost plus the housekeeping and
        front-desk time it adds at straight time (labour standards x wages; departure share
        1 / the true mean stay). Pricing on the variable cost alone maximised the
        margin before labour and underpriced soft nights."""
        f = self.facts
        std, wage = f["labour_standards"], f["pay_rules"]["wage_hourly"]
        dep = 1 / guests.mean_los(self.config)
        hk = dep * std["clean_minutes_departure"] + (1 - dep) * std["clean_minutes_stayover"]
        fd = dep * std["front_desk_minutes_per_arrival"]
        var = float(f["costs"]["variable_per_occupied_room_night"])
        return var + (hk * wage["housekeeping"] + fd * wage["front_desk"]) / 60

    def known(self, night: int) -> bool:
        return str(night) in self.oracle.get("nights", {})

    def shoppers(
        self, segment: str, arrival: int, lead_lo: int, lead_hi: int, surviving: bool = False
    ) -> float:
        """Expected shoppers of `segment` for `arrival` with a lead in [lead_lo, lead_hi]
        (`demand.shopper_mean` summed over those booking days; leisure at today's lift). With
        `surviving`, each lead is weighted by the chance its booking is still there on arrival."""
        cfg = self.config
        sp = cfg.segment(segment)
        lo, hi = max(0, lead_lo), min(sp.lead_max, lead_hi)
        if hi < lo:
            return 0.0
        pmf = demand.lead_pmf(sp)
        if surviving:
            mass = sum(pmf[k] * self.survival_new(segment, k) for k in range(lo, hi + 1))
        else:
            mass = sum(pmf[lo : hi + 1])
        wd = cfg.weekday(arrival)
        ei = float(self.oracle["nights"][str(arrival)]["event_index"])
        mult = float(self.oracle["marketing"]["mult_today"]) if segment == "leisure" else 1.0
        return cfg.base_shoppers[segment] * ei * sp.dow[wd] * mass * mult

    def pending_shocks(self, night: int) -> list[tuple[int, float]]:
        """(market day, mult) of the shocks covering `night` the market does not know yet."""
        out = [
            (int(s["market_day"]), float(s["mult"]))
            for s in self.oracle.get("shocks", [])
            if s["nights"][0] <= night <= s["nights"][1] and int(s["market_day"]) > self.day
        ]
        return sorted(out)

    def comp_on(self, night: int, day: int) -> float:
        """The comp rate shoppers booking `night` on `day` will see: tonight's rate times every
        pending shock the market learns of by then (`market.comp_rate`'s index exponent)."""
        e = self.config.params.comp_demand_exponent
        c = self.comp_rate(night)
        for md, mult in self.pending_shocks(night):
            if md <= day:
                c *= mult**e
        return c

    def stay_survival(self, segment: str, nights_on: int) -> float:
        """P(a stay of `segment` that covers a night also covers the night `nights_on` later)."""
        q = 1.0 - 1.0 / self.config.segment(segment).los_mean
        return q**nights_on if q > 0 else float(nights_on == 0)

    def cancel_rates(self, segment: str) -> tuple[float, float, float]:
        """(p_early, p_late, no_show) of the segment (`reservations.cancel_split`)."""
        g = self.seg(segment)
        p_early, p_late = cancel_split(
            float(g["cancel_overall"]), float(g["late_wash"]), float(g["no_show"])
        )
        return p_early, p_late, float(g["no_show"])

    def survival_new(self, segment: str, lead: int) -> float:
        """P(a booking made `lead` days out is still there on arrival), as
        `reservations.draw_cancellation` times it: the early window needs a lead of 4 or more,
        the late window a lead of 1 or more; a booking that never cancels may not show."""
        p_early, p_late, ns = self.cancel_rates(segment)
        cancel = (p_early if lead >= 4 else 0.0) + (p_late if lead >= 1 else 0.0)
        return (1.0 - cancel) * (1.0 - ns)

    def survival_on_books(self, segment: str, lead: int) -> float:
        """P(a booking on the books `lead` days out is still there on arrival). The late
        cancellations of bookings still on the books 3 days out fall uniformly on the last 3
        days, so min(lead, 3)/3 of them are still to come; further out, the booking also
        faces part of its early window (`ORACLE_EARLY_LEFT`)."""
        p_early, p_late, ns = self.cancel_rates(segment)
        late = p_late / (1.0 - p_early) if p_early < 1 else 0.0  # given on the books at 3 days
        surv = (1.0 - late * min(lead, 3) / 3) * (1.0 - ns)
        if lead > 3:
            surv *= 1.0 - ORACLE_EARLY_LEFT * p_early
        return surv

    # ---- the true demand model

    def model(self, night: int) -> _NightModel:
        m = self._models.get(night)
        if m is not None:
            return m
        t = self.day
        bounds = [t] + [md for md, _ in self.pending_shocks(night)] + [night + 1]
        regimes: list[tuple[float, dict[str, float], dict[str, float]]] = []
        for j in range(len(bounds) - 1):
            d0, d1 = bounds[j], min(bounds[j + 1] - 1, night)
            if d1 < d0:
                continue
            w = dict.fromkeys(SEGMENTS, 0.0)
            ws = dict.fromkeys(SEGMENTS, 0.0)
            for s in SEGMENTS:
                for a in range(t, night + 1):
                    if a < d0:
                        continue  # nobody books an arrival after it has passed
                    lo, hi = a - min(a, d1), a - d0
                    stay = self.stay_survival(s, night - a)
                    w[s] += self.shoppers(s, a, lo, hi) * stay
                    ws[s] += self.shoppers(s, a, lo, hi, surviving=True) * stay
            regimes.append((self.comp_on(night, d0), w, ws))
        row = self.forecast[night]
        books = row["on_books"]
        held = int(books.get("group", 0)) + int(row["group_block_rooms"])
        held_t = sum(int(books.get(s, 0)) * self.survival_on_books(s, night - t) for s in SEGMENTS)
        m = _NightModel(regimes=regimes, room=self.total_rooms - held - held_t)
        self._models[night] = m
        return m

    def evaluate_by_type(self, night: int, bar: float) -> dict[str, tuple[float, float]]:
        """Per room type, (surviving room-nights demanded, their margin) at `bar` for `night`:
        shoppers x the MNL shares, net of commission and variable cost."""
        cfg = self.config
        tariff = {"standard": bar, "premium": bar + float(cfg.premium_differential)}
        var = self.room_night_cost()
        comm = self.facts["commission"]
        out = {t: [0.0, 0.0] for t in ROOM_TYPES}  # a fixed order: float sums stay deterministic
        for comp, _, ws in self.model(night).regimes:
            for s in SEGMENTS:
                if ws[s] <= 0:
                    continue
                pr = demand.choice_probs(cfg, s, *_guest(cfg, bar), comp, set(_TYPES))
                c = float(comm.get(s, 0.0))
                for t in ROOM_TYPES:
                    out[t][0] += ws[s] * pr[t]
                    out[t][1] += ws[s] * pr[t] * (tariff[t] * (1 - c) - var)
        return {t: (d, m) for t, (d, m) in out.items()}

    def evaluate(self, night: int, bar: float) -> tuple[float, float]:
        """(surviving room-nights demanded, their margin) at `bar` for `night`, both types."""
        by_type = self.evaluate_by_type(night, bar).values()
        return sum(d for d, _ in by_type), sum(m for _, m in by_type)

    def to_come(self, night: int) -> dict[str, float]:
        """True room-nights still to come per segment, at the inside share at market (the
        forecast's definition, with the true index and no forecast error)."""
        tc = self._to_come.get(night)
        if tc is None:
            inside = 1.0 - float(self.oracle["outside_share_at_market"])
            tc = dict.fromkeys(SEGMENTS, 0.0)
            for _, w, _ in self.model(night).regimes:
                for s in SEGMENTS:
                    tc[s] += w[s] * inside
            self._to_come[night] = tc
        return tc

    # ---- the context's demand reads, answered with the truth

    def demand(self, night: int) -> float:
        if not self.known(night) or self.cfg is None:
            return super().demand(night)
        row = self.forecast[night]
        held = float(row["on_books_total"]) + float(row["group_block_rooms"])
        return held + sum(self.to_come(night).values())

    def occupancy(self, night: int) -> float:
        if not self.known(night) or self.cfg is None:
            return super().occupancy(night)
        rooms = self.total_rooms
        return self.demand(night) / rooms if rooms else 0.0

    def need_shifts(self, department: str) -> list[float]:
        """True mandatory work over the need window (`get_operations`' rule on true demand);
        maintenance keeps the view's repair need."""
        if department == "maintenance" or self.cfg is None:
            return super().need_shifts(department)
        nights = self.operations["departments"][department]["need_shifts_by_night"]
        los = guests.mean_los(self.config)
        out = []
        for n in (int(k) for k in nights):
            occ = min(self.demand(n), self.total_rooms)
            arr = occ / los
            out.append(labour.work_shifts(self.config, arr, occ - arr, arr, 0.0)[department])
        return out


def oracle_ctx(ctx: DayContext) -> OracleDayContext:
    """The oracle's rules only ever run on an `OracleDayContext`."""
    assert isinstance(ctx, OracleDayContext)
    return ctx


# ---------------------------------------------------------------------------- the policy


class OraclePolicy(HeuristicPolicy):
    name = "oracle"

    def make_context(self, env: HotelEnv, **fields: Any) -> DayContext:
        return OracleDayContext(oracle=env.oracle_view(), cfg=env.cfg, **fields)

    # ---- prices

    def grid_best(
        self, ctx: OracleDayContext, night: int, room: float
    ) -> tuple[float, float, float]:
        """(BAR, surviving demand, margin) maximising the night's `capped_margin` on the grid.
        Ties go to the higher price; a night with no free room takes the top of the grid."""
        grid = price_grid(ctx.comp_rate(night), ctx.facts["bar_bounds"], self.gst_kinks(ctx))
        best = (grid[-1], *ctx.evaluate(night, grid[-1]))
        if room > 0:
            best_v = -math.inf
            for p in grid:
                v = self.capped_margin(ctx, night, p, room)
                if v >= best_v - 1e-9:
                    best, best_v = (p, *ctx.evaluate(night, p)), v
        return best

    @staticmethod
    def capped_margin(ctx: OracleDayContext, night: int, bar: float, room: float) -> float:
        """The night's expected margin at `bar` when `room` rooms are free: expected bookings =
        true shoppers x MNL inside share, each room type capped at its share of the free rooms
        (the share of the rooms in service). A capped type keeps the margin of the bookings it
        can seat. One cap on both types let the oracle cut prices for
        premium demand the premium rooms could not seat, and on nagpur its prices lost to the
        heuristic's. Counting the capped type's overflow on the other type (the env drops a
        sold-out type from a shopper's choice set) priced worse over the season (A/B test:
        udaipur -₹5.1 lakh, nagpur -₹70k, delhi +₹1.3 lakh): per-night pricing does not see the
        long stays cheaper full nights attract, and the conservative cap offsets that."""
        v = 0.0
        for t, (dem, mar) in ctx.evaluate_by_type(night, bar).items():
            cap = room * type_share(ctx, t)
            v += mar * min(1.0, cap / dem) if dem > 0 else 0.0
        return v

    def gst_kinks(self, ctx: DayContext) -> tuple[float, ...]:
        """The BARs at which a slab changes: the threshold for a standard room
        and the threshold less the differential for a premium one; none while GST is flat."""
        tax = ctx.facts["tax"]
        if tax["gst_above"] == tax["gst_at_or_below"]:
            return ()
        t = float(tax["gst_threshold"])
        return (t, t - float(ctx.facts["premium_differential"]))

    def free_rooms(self, ctx: OracleDayContext, night: int) -> float:
        """The rooms the price sells into: the model's free rooms (overbooking never feeds back
        into prices, group worth or marketing)."""
        return ctx.model(night).room

    def best_price(self, ctx: OracleDayContext, night: int) -> tuple[float, float, float]:
        m = ctx.model(night)
        if m.best is None:
            m.best = self.grid_best(ctx, night, self.free_rooms(ctx, night))
        return m.best

    def target_bar(self, ctx: DayContext, night: int) -> float:
        o = oracle_ctx(ctx)
        if not o.known(night):
            return super().target_bar(ctx, night)
        return self.best_price(o, night)[0]

    @staticmethod
    def _margin_of(ctx: OracleDayContext, best: tuple[float, float, float]) -> float:
        p, dem, mar = best
        if dem > 0:
            return mar / dem
        comm = ctx.facts["commission"]
        c = sum(comm.values()) / len(comm) if comm else 0.0
        return p * (1 - c) - ctx.room_night_cost()

    def room_night_margin(self, ctx: OracleDayContext, night: int) -> float:
        """Margin of one more transient room-night at the oracle's price (mix of types and
        segments as the MNL predicts)."""
        return self._margin_of(ctx, self.best_price(ctx, night))

    def walk_cost(self, ctx: OracleDayContext, night: int) -> float:
        """Comp rate + walk package + V x walk weight x (reference score - walk score)."""
        term = ctx.facts["terminal"]
        return (
            ctx.comp_rate(night)
            + float(ctx.facts["costs"]["walk_package"])
            + float(term["guest_star_value"])
            * float(term["walk_weight"])
            * (float(term["reference_score"]) - float(term["walk_score"]))
        )

    def unrefilled_shrink(self, ctx: OracleDayContext, night: int, bar: float) -> float:
        """Expected bookings of a full house that leave and are not resold: every no-show, and
        the late cancellations (on the books 3 days out) beyond what the true shoppers of the
        last 3 days book at `bar` (a cancellation on a sold-out night reopens a room for them).
        Transient rooms are split by the true segment mix."""
        row = ctx.forecast[night]
        books, tc = row["on_books"], ctx.to_come(night)
        mix = {s: float(books.get(s, 0)) + tc[s] for s in SEGMENTS}
        total = sum(mix.values())
        transient = ctx.total_rooms - int(books.get("group", 0)) - int(row["group_block_rooms"])
        if total <= 0 or transient <= 0:
            return 0.0
        cfg = ctx.config
        no_show = late = short = 0.0
        last = min(2, night - ctx.day)
        for s in SEGMENTS:
            n_s = transient * mix[s] / total
            p_early, p_late, ns = ctx.cancel_rates(s)
            no_show += n_s * ns
            late += n_s * (p_late / (1.0 - p_early) if p_early < 1 else 0.0)
            pr = demand.choice_probs(
                cfg, s, *_guest(cfg, bar), ctx.comp_on(night, night), set(_TYPES)
            )
            short += ctx.shoppers(s, night, 0, last) * (pr["standard"] + pr["premium"])
        return no_show + max(0.0, late - short)

    def overbook_limit(self, ctx: OracleDayContext, night: int) -> int:
        """The newsvendor limit (>= 0) for a night truly sold out (0 otherwise): the true wash a
        full house cannot refill (`unrefilled_shrink`, at the oracle's price) against the walk
        cost, within the cap."""
        m = ctx.model(night)
        if m.limit is not None:
            return m.limit
        m.limit = 0
        if ctx.occupancy(night) >= SOLD_OUT_OCC:
            best = self.best_price(ctx, night)
            lam = self.unrefilled_shrink(ctx, night, best[0])
            cap = int(ctx.facts["overbook_cap_rooms"])
            m.limit = newsvendor_overbook(
                lam, self._margin_of(ctx, best), self.walk_cost(ctx, night), cap
            )
        return m.limit

    def overbook_target(self, ctx: DayContext, night: int) -> int:
        """The newsvendor limit on the true unrefilled wash (`overbook_limit`)."""
        o = oracle_ctx(ctx)
        if not o.known(night):
            return super().overbook_target(ctx, night)
        return max(0, min(int(o.facts["overbook_cap_rooms"]), self.overbook_limit(o, night)))

    # ---- marketing

    def marketing_target(self, ctx: DayContext) -> float:
        """The steady spend where the true curve's marginal margin is 1. The gain per unit of
        lift is the leisure margin of one booking day's shoppers (at the lag, averaged over a
        week of booking days), counted only on nights the oracle's price does not fill."""
        o = oracle_ctx(ctx)
        mk = o.oracle["marketing"]
        lift, scale = float(mk["max_lift"]), float(mk["scale"])
        start = o.day + int(mk["lag_days"])
        days = list(range(start, min(o.horizon, start + ORACLE_MKT_DAYS)))
        if not days or lift <= 0 or scale <= 0:
            return 0.0
        mult = float(mk["mult_today"])
        priced = set(o.nights(PRICE_NIGHTS))
        cfg = o.config
        diff = float(cfg.premium_differential)
        var = o.room_night_cost()
        c = float(o.facts["commission"].get("leisure", 0.0))
        per_night: dict[int, tuple[float, bool]] = {}  # night -> (price, has spare rooms)
        gain = 0.0
        for d in days:
            for a in range(d, o.horizon):
                lead = a - d
                n_sh = o.shoppers("leisure", a, lead, lead, surviving=True) / mult  # no lift
                if n_sh <= 0:
                    continue
                if a not in per_night:
                    p = self.target_bar(o, a) if a in priced else o.bar(a)
                    dem, _ = o.evaluate(a, p)
                    per_night[a] = (p, dem < self.free_rooms(o, a))
                p, spare = per_night[a]
                if not spare:
                    continue
                pr = demand.choice_probs(
                    cfg, "leisure", *_guest(cfg, p), o.comp_on(a, d), set(_TYPES)
                )
                rn = sum(o.stay_survival("leisure", k) for k in range(o.horizon - a))
                margin = pr["standard"] * (p * (1 - c) - var)
                margin += pr["premium"] * ((p + diff) * (1 - c) - var)
                gain += n_sh * rn * margin
        gain /= len(days)
        spend = marketing_spend(gain, lift, scale)
        return float(min(o.facts["marketing_max_daily"], max(0, round(spend))))

    # ---- groups

    def group_worth(self, ctx: DayContext, nights: dict[int, int], rate: float, ev: dict) -> float:
        """The block's margin at the hidden pickup (picked rooms at rate + ancillary x margin -
        variable cost, plus the attrition damages on the shortfall beyond the allowance) minus
        the true transient margin it displaces: the oracle's standard-room demand at the oracle's
        price beyond the standard rooms left once the picked rooms and the plan's earlier groups
        are seated (a block takes standard rooms; each type has its own cap, `capped_margin`)."""
        o = oracle_ctx(ctx)
        hidden = o.oracle.get("events", {}).get(ev["id"])
        if hidden is None or not all(o.known(n) for n in nights):
            return super().group_worth(ctx, nights, rate, ev)
        pickup = float(hidden["pickup"])
        g = o.facts["groups"]
        allow, damages = float(g["attrition_allowance"]), float(g["attrition_damages"])
        var = o.room_night_cost()
        anc = float(ev["params"].get("ancillary", 0.0)) * float(g["ancillary_margin"])
        worth = 0.0
        for n, rooms in nights.items():
            picked = round(rooms * pickup)
            worth += picked * (rate + anc - var)
            worth += damages * rate * max(0.0, rooms - picked - allow * rooms)
            p = self.best_price(o, n)[0]
            dem, mar = o.evaluate_by_type(n, p)["standard"]
            free = self.free_rooms(o, n) * type_share(o, "standard") - o.held.get(n, 0) - picked
            displaced = max(0.0, min(float(picked), dem - free))
            worth -= displaced * (mar / dem if dem > 0 else self.room_night_margin(o, n))
        return worth

    def on_group_request(self, ctx: DayContext, ev: dict) -> dict | None:
        """Counter at the hidden maximum rate when the block pays there; otherwise accept at the
        offer if it pays, else decline. Blocks that do not fit are declined (inherited check)."""
        o = oracle_ctx(ctx)
        hidden = o.oracle.get("events", {}).get(ev["id"])
        if hidden is None:
            return super().on_group_request(ctx, ev)
        p = ev["params"]
        nights = {int(n): int(r) for n, r in p["nights"].items()}
        offered = float(p["offered"])
        if not nights or not self._group_fits(ctx, nights):
            return self._respond(ev, "decline")
        max_rate = math.floor(float(hidden["max_rate"]) * 100) / 100
        if max_rate > offered and self.group_worth(ctx, nights, max_rate, ev) >= 0:
            choice = self._respond(ev, "counter", max_rate)
        elif self.group_worth(ctx, nights, offered, ev) >= 0:
            choice = self._respond(ev, "accept")
        else:
            return self._respond(ev, "decline")
        for n, r in nights.items():
            ctx.held[n] = ctx.held.get(n, 0) + r
        return choice

    # ---- complaints

    def on_complaint(self, ctx: DayContext, ev: dict) -> dict | None:
        """Mild: apologise. Otherwise refund exactly the severity's threshold when it is within
        the stay value and cheaper than leaving it unresolved: that replaces the
        stay's record (weight w_s, score s_s) with the override (w_c, s_c), costing
        (w_c (q0 - s_c) + w_s (s_s - q0)) x V of guest flow. Else ignore."""
        o = oracle_ctx(ctx)
        hidden = o.oracle.get("events", {}).get(ev["id"])
        if hidden is None or o.cfg is None:
            return super().on_complaint(ctx, ev)
        sev = hidden["severity"]
        if sev == "mild":
            return self._respond(ev, "apologize")
        value = float(ev["params"].get("stay_value", 0.0))
        thr = events.refund_threshold(o.config, sev)
        term = o.facts["terminal"]
        q0 = float(term["reference_score"])
        unresolved = (
            float(term["complaint_weight"]) * (q0 - float(term["complaint_score"]))
            + float(hidden["stay_weight"]) * (float(hidden["stay_score"]) - q0)
        ) * float(term["guest_star_value"])
        if 0 < thr <= value and thr < unresolved:
            return self._respond(ev, "refund", thr)
        return self._respond(ev, "ignore")
