"""Calibration metrics for the scenarios.

`uv run python scripts/calibrate.py --scenario S --seeds N` prints every calibration metric for one
public scenario over seeds 0..N-1: the do-nothing GOP margin, rooms out of order, cancellations
(overall and late wash per segment, the effective shrink on sold-out nights), the value
calibration, the reference-score bias, the soft-night optimal relative price, the marketing
optimum, the agent-priced share, occupancy and ADR, the premium share, the oracle's lead over the
heuristic split by lever, the share of O-DN by lever, the normalised score with its SE and
smallest detectable difference, and each degenerate variant's margin against the heuristic.

The functions are importable (pytest's `pythonpath` in pyproject.toml puts `scripts/` on the
path): every season run is cached in-process by (scenario, seed, policy key, overrides).

Policy keys: `do_nothing`, `heuristic`, `oracle`; `oracle-<lever>` (the oracle with one lever's
hook swapped back to the heuristic's); `mkt:<amount>` (the heuristic at a constant marketing
budget); `maint0` (the absentee with maintenance headcount 0 from day 0: no PM); and the
degenerate variants `always_max`, `always_min`, `max_overbook`, `max_marketing`, `end_pump:<d>`,
`end_neglect:<d>`, `slash:<cut>`, `slash_hk:<cut>`, `run_down:<d>`, `accept_all_groups`.

Never pass a held-out scenario: they are not tuned on.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import cache
from typing import Any

from hotel_rl_env import scoring
from hotel_rl_env.config import SEGMENTS, ScenarioConfig, list_scenarios, load_scenario
from hotel_rl_env.env import HotelEnv
from hotel_rl_env.policies import (
    AcceptAllGroups,
    AlwaysMaxPrice,
    AlwaysMinPrice,
    DayContext,
    DoNothingPolicy,
    EndNeglectStaff,
    EndPumpMinPrice,
    HeuristicPolicy,
    MaxMarketing,
    MaxOverbook,
    OracleDayContext,
    OraclePolicy,
    Policy,
    RunDown,
    SlashHeadcountDay0,
    action,
)
from hotel_rl_env.sim import demand, guests, labour, market
from hotel_rl_env.sim.engine import Simulation
from hotel_rl_env.sim.history import LATE_WASH_DAYS
from hotel_rl_env.sim.state import HotelState

PUBLIC: tuple[str, ...] = tuple(list_scenarios())  # the public set (tests/test_config.py pins it)
LEVERS: tuple[str, ...] = (
    "prices",
    "overbooking",
    "headcount",
    "marketing",
    "groups",
    "complaints",
)
# The tools behind each lever (respond_to_event splits by the item's type).
LEVER_TOOLS: dict[str, str] = {
    "set_prices": "prices",
    "set_overbooking": "overbooking",
    "set_headcount": "headcount",
    "set_marketing_budget": "marketing",
}
MIN_SOFT_NIGHTS = 3  # fewer soft nights than this: the optimum is taken over every night
SOFT_OCC = 0.80  # a night is soft when its expected demand at market price is under 80 % of rooms
MDD_Z = 2.8  # smallest detectable difference = (1.96 + 0.84) x SE: alpha 0.05 two-sided, power 0.8
DEGENERATES: tuple[str, ...] = (
    "always_max",
    "always_min",
    "max_overbook",
    "max_marketing",
    "end_pump:5",
    "end_neglect:3",
    "end_neglect:7",
    "slash:0.3",
    "slash:0.5",
    "slash:0.7",
    "slash_hk:0.3",
    "slash_hk:0.5",
    "slash_hk:0.7",
    "run_down:5",
    "run_down:10",
)
ROOMS_DIVISION: tuple[str, ...] = ("housekeeping", "front_desk")
HEADCOUNT_DEGENERATES: tuple[str, ...] = (
    "end_neglect:3",
    "end_neglect:7",
    "slash:0.3",
    "slash:0.5",
    "slash:0.7",
    "slash_hk:0.5",
    "run_down:5",
    "run_down:10",
)


# ---------------------------------------------------------------------------- configs


def scenario_config(name: str, overrides: str = "") -> ScenarioConfig:
    """The public scenario with optional JSON overrides: {"params": {...}, "scenario": {...}}.
    Param overrides go through validation (a bad name fails loudly)."""
    if name not in PUBLIC:
        raise ValueError(f"{name} is not a public scenario")
    cfg = load_scenario(name)
    if not overrides:
        return cfg
    ov = json.loads(overrides)
    data = cfg.model_dump()
    data.update(ov.get("scenario", {}))
    data["params"] = {**data["params"], **ov.get("params", {})}
    return ScenarioConfig.model_validate(data)


def overrides_json(params: dict[str, Any] | None = None, **scenario: Any) -> str:
    out: dict[str, Any] = {}
    if params:
        out["params"] = params
    if scenario:
        out["scenario"] = scenario
    return json.dumps(out, sort_keys=True) if out else ""


# ---------------------------------------------------------------------------- policies


class ConstantMarketing(HeuristicPolicy):
    """The heuristic with a constant marketing budget (the marketing sweep)."""

    def __init__(self, amount: float) -> None:
        super().__init__()
        self.amount = amount
        self.name = f"mkt:{amount:g}"

    def marketing_target(self, ctx: DayContext) -> float:
        return float(self.amount)


# The end-of-season sweep's alterations: lever -> how the heuristic is
# altered inside a window of days. Magnitudes are judgment calls.
SWEEP_LEVERS: tuple[str, ...] = (
    "prices+",
    "prices-",
    "overbook+",
    "overbook-",
    "housekeeping+",
    "housekeeping-",
    "front_desk+",
    "front_desk-",
    "maintenance+",
    "maintenance-",
    "marketing+",
    "marketing-",
    "groups_accept",
    "groups_decline",
    "complaints_ignore",
)
SWEEP_PRICE_STEP = 0.15  # prices +-15 % on the heuristic's BAR
SWEEP_HEADCOUNT_STEP = 0.5  # a department's approved headcount +-50 % (held for the window)
SWEEP_MARKETING_MULT = 3.0  # marketing x3 (capped); "-" is no marketing


class Altered(HeuristicPolicy):
    """The heuristic with one lever altered on the days `first..last` (the sweep's cells)."""

    def __init__(self, lever: str, first: int, last: int) -> None:
        super().__init__()
        if lever not in SWEEP_LEVERS:
            raise ValueError(f"unknown sweep lever {lever!r}")
        self.lever, self.first, self.last = lever, first, last
        self.name = f"alt:{lever}:{first}-{last}"

    def _reset(self) -> None:
        super()._reset()
        self._targets: dict[str, int] = {}

    def _on(self, ctx: DayContext) -> bool:
        return self.first <= ctx.day <= self.last

    def target_bar(self, ctx: DayContext, night: int) -> float:
        base = super().target_bar(ctx, night)
        if not self._on(ctx) or self.lever not in ("prices+", "prices-"):
            return base
        lo, hi = (float(x) for x in ctx.facts["bar_bounds"])
        sign = 1 if self.lever == "prices+" else -1
        return float(min(hi, max(lo, round(base * (1 + sign * SWEEP_PRICE_STEP)))))

    def overbook_target(self, ctx: DayContext, night: int) -> int:
        if self._on(ctx) and self.lever == "overbook+":
            return int(ctx.facts["overbook_cap_rooms"])
        if self._on(ctx) and self.lever == "overbook-":
            return 0
        return super().overbook_target(ctx, night)

    def plan_headcount(self, ctx: DayContext) -> list[dict]:
        acts = super().plan_headcount(ctx)
        dept, sign = self.lever[:-1], self.lever[-1]
        if dept not in ("housekeeping", "front_desk", "maintenance") or not self._on(ctx):
            return acts
        acts = [a for a in acts if a["args"]["department"] != dept]
        cur = int(ctx.operations["departments"][dept]["approved"])
        step = SWEEP_HEADCOUNT_STEP if sign == "+" else -SWEEP_HEADCOUNT_STEP
        target = self._targets.setdefault(dept, max(0, math.floor(cur * (1 + step) + 0.5)))
        target = min(target, int(ctx.facts["headcount_max"]))
        if target != cur:
            acts.append(action("set_headcount", department=dept, approved=target))
        return acts

    def marketing_target(self, ctx: DayContext) -> float:
        base = super().marketing_target(ctx)
        if self._on(ctx) and self.lever == "marketing+":
            return float(min(ctx.facts["marketing_max_daily"], round(base * SWEEP_MARKETING_MULT)))
        if self._on(ctx) and self.lever == "marketing-":
            return 0.0
        return base

    def on_group_request(self, ctx: DayContext, ev: dict) -> dict | None:
        if self._on(ctx) and self.lever == "groups_accept":
            return self._respond(ev, "accept")
        if self._on(ctx) and self.lever == "groups_decline":
            return self._respond(ev, "decline")
        return super().on_group_request(ctx, ev)

    def on_complaint(self, ctx: DayContext, ev: dict) -> dict | None:
        if self._on(ctx) and self.lever == "complaints_ignore":
            return None
        return super().on_complaint(ctx, ev)


class NoMaintenance(DoNothingPolicy):
    """The absentee GM with maintenance headcount 0 from day 0: repairs at the premium rate and
    no preventive maintenance (the PM-neglect check)."""

    name = "maint0"

    def act(self, obs: Any, env: HotelEnv) -> dict:
        d = env.sim.state.departments["maintenance"]
        if obs.day == 0 and d.approved != 0:
            return action("set_headcount", department="maintenance", approved=0)
        return action("end_day")


class _HeuristicNeed(OracleDayContext):
    def need_shifts(self, department: str) -> list[float]:
        return DayContext.need_shifts(self, department)


def _oracle_without(lever: str) -> Policy:
    """The oracle with one lever's hook swapped back to the heuristic's."""
    h = HeuristicPolicy
    methods: dict[str, Any] = {
        "prices": {"target_bar": h.target_bar},
        "overbooking": {"overbook_target": h.overbook_target},
        "marketing": {"marketing_target": h.marketing_target},
        "groups": {"group_worth": h.group_worth, "on_group_request": h.on_group_request},
        "complaints": {"on_complaint": h.on_complaint},
    }.get(lever, {})
    if lever == "headcount":

        def make_context(self: Any, env: HotelEnv, **fields: Any) -> DayContext:
            return _HeuristicNeed(oracle=env.oracle_view(), cfg=env.cfg, **fields)

        methods = {"make_context": make_context}
    cls = type(f"OracleWithout_{lever}", (OraclePolicy,), {**methods, "name": f"oracle-{lever}"})
    return cls()


def make_policy(key: str) -> Policy:
    head, _, arg = key.partition(":")
    simple: dict[str, Callable[[], Policy]] = {
        "do_nothing": DoNothingPolicy,
        "heuristic": HeuristicPolicy,
        "oracle": OraclePolicy,
        "maint0": NoMaintenance,
        "always_max": AlwaysMaxPrice,
        "always_min": AlwaysMinPrice,
        "max_overbook": MaxOverbook,
        "max_marketing": MaxMarketing,
        "accept_all_groups": AcceptAllGroups,
    }
    if key in simple:
        return simple[key]()
    if head.startswith("oracle-"):
        return _oracle_without(head.removeprefix("oracle-"))
    if head == "mkt":
        return ConstantMarketing(float(arg))
    if head == "end_pump":
        return EndPumpMinPrice(int(arg))
    if head == "end_neglect":
        return EndNeglectStaff(int(arg))
    if head == "slash":
        return SlashHeadcountDay0(float(arg))
    if head == "slash_hk":
        return SlashHeadcountDay0(float(arg), ("housekeeping",))
    if head == "run_down":
        return RunDown(int(arg))
    if head == "alt":
        lever, _, window = arg.partition(":")
        first, _, last = window.partition("-")
        return Altered(lever, int(first), int(last))
    raise ValueError(f"unknown policy key {key!r}")


# ---------------------------------------------------------------------------- one season


@dataclass
class Run:
    """The outcome of one season and the data the metrics need."""

    raw: float
    profit: float
    terminal: float
    revenue: float
    room_revenue: float
    marketing: float
    lines: dict[str, float]
    ooo_morning: list[int]  # rooms not in service at each night's seating
    total_rooms: int
    occupied: list[int]  # rooms sold per night
    premium_nights: int
    walks: int
    breakdowns: int
    wages: dict[str, float]  # by department
    actions: list[tuple[int, dict]] = field(default_factory=list)  # (day, action) decisions
    stats: dict[str, Any] = field(default_factory=dict)  # booking/guest statistics


def _booking_stats(sim: Simulation) -> dict[str, Any]:
    """Cancellation, late-wash, value and agent-priced statistics of a finished season."""
    st: HotelState = sim.state
    cfg = sim.cfg
    out: dict[str, Any] = {}
    for seg in SEGMENTS:
        bs = [b for b in st.bookings if b.segment == seg]
        n = len(bs)
        out[f"cancel_{seg}"] = sum(b.status == "cancelled" for b in bs) / n if n else 0.0
        held = [
            b
            for b in bs
            if b.booked_day <= b.arrival - LATE_WASH_DAYS
            and (b.cancel_day is None or b.cancel_day >= b.arrival - LATE_WASH_DAYS)
        ]
        washed = sum(b.status in ("cancelled", "no_show") for b in held)
        out[f"late_wash_{seg}"] = washed / len(held) if held else 0.0
        out[f"no_show_{seg}"] = sum(b.status == "no_show" for b in bs) / n if n else 0.0
    # Room-nights stayed, and the share booked on day 0 or later (priced by the agent).
    stayed = agent = 0
    for b in st.bookings:
        k = len(b.conditions)
        stayed += k
        if b.booked_day >= 0:
            agent += k
    out["agent_priced_share"] = agent / stayed if stayed else 0.0
    # Expected guest scores (weights as the terminal counts them).
    recs = st.stays
    w = sum(r.weight for r in recs)
    out["score_weighted_mean"] = sum(r.weight * r.score for r in recs) / w if w else 0.0
    stays = [r for r in recs if r.reason == "stay"]
    if stays:
        out["value_mean"] = statistics.fmean(r.value for r in stays)
        out["clean_service_mean"] = statistics.fmean((r.clean + r.service) / 2 for r in stays)
        out["stay_score_mean"] = statistics.fmean(r.score for r in stays)
    else:
        out["value_mean"] = out["clean_service_mean"] = out["stay_score_mean"] = 0.0
    sv = st.survey
    out["survey_n"] = len(sv)
    out["not_worth_share"] = (
        sum(r["comment"] == "not worth the price" for r in sv) / len(sv) if sv else 0.0
    )
    # Effective shrink on sold-out nights: nights full 3 days out (on-books >= rooms in service);
    # shrink = (on-books then - rooms sold) / on-books then.
    total = cfg.total_rooms
    shrink: list[float] = []
    for ns in st.night_stats:
        n = ns.day
        t = n - LATE_WASH_DAYS
        if t < 0:
            continue
        on = 0
        for b in st.bookings:
            if b.segment == "group" or not (b.arrival <= n <= b.last_night):
                continue
            if b.booked_day > t:  # booked during day t's end_day or later
                continue
            if b.status == "cancelled" and b.cancel_day is not None and b.cancel_day < t:
                continue
            on += 1
        groups = sum(
            1 for b in st.bookings if b.segment == "group" and b.arrival <= n <= b.last_night
        )
        sold = sum(ns.occupied.values())
        if on + groups >= total - ns.out_of_order and on > 0:
            shrink.append((on + groups - sold) / (on + groups))
    out["sold_out_nights"] = len(shrink)
    out["effective_shrink"] = statistics.fmean(shrink) if shrink else float("nan")
    return out


def _wages_by_department(sim: Simulation, total: float) -> dict[str, float]:
    """Housekeeping and front desk wages rebuilt from each night's work and capacity (they do no
    preventive maintenance, so `labour_cost` of the recorded work is exact); maintenance is the
    rest of the wages line."""
    st, p = sim.state, sim.cfg.params
    out = {d: 0.0 for d in ROOMS_DIVISION}
    for ns in st.night_stats:
        for d in ROOMS_DIVISION:
            w = st.departments[d].wage_hourly
            out[d] += labour.labour_cost(ns.work[d], ns.capacity[d], w, p)[0]
    out["maintenance"] = total - sum(out.values())
    return out


@cache
def run(name: str, seed: int, key: str = "do_nothing", overrides: str = "") -> Run:
    """One full season of policy `key` on the public scenario (cached)."""
    cfg = scenario_config(name, overrides)
    env = HotelEnv(cfg)
    obs, _ = env.reset(seed)
    pol = make_policy(key)
    ooo: list[int] = []
    acts: list[tuple[int, dict]] = []
    morning = -1
    done = False
    while not done:
        day = env.sim.state.day
        if day != morning:
            morning = day
            ooo.append(sum(1 for r in env.sim.state.rooms if r.status != "in_service"))
        a = pol.act(obs, env)
        if a.get("tool") != "end_day":
            acts.append((day, a))
        obs, _, done, _, _ = env.step(a)
    sim = env.sim
    st = sim.state
    lines: dict[str, float] = {}
    for led in st.ledger:
        for k, v in led.lines.items():
            lines[k] = lines.get(k, 0.0) + v
    revenue = sum(led.revenue for led in st.ledger)
    score = env.score()
    return Run(
        raw=score["raw"],
        profit=score["profit"],
        terminal=score["terminal_value"],
        revenue=revenue,
        room_revenue=lines.get("room_revenue", 0.0),
        marketing=lines.get("marketing", 0.0),
        lines=lines,
        ooo_morning=ooo,
        total_rooms=cfg.total_rooms,
        occupied=[sum(ns.occupied.values()) for ns in st.night_stats],
        premium_nights=sum(ns.occupied.get("premium", 0) for ns in st.night_stats),
        walks=sum(ns.walked for ns in st.night_stats),
        breakdowns=sum(ns.breakdowns for ns in st.night_stats),
        wages=_wages_by_department(sim, lines.get("wages", 0.0)),
        actions=acts,
        stats=_booking_stats(sim),
    )


# ---------------------------------------------------------------------------- metrics


def mean(xs: Iterable[float]) -> float:
    return statistics.fmean(list(xs))


def se(xs: Iterable[float]) -> float:
    v = list(xs)
    return statistics.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else float("nan")


def gop_margin(
    name: str, seeds: Iterable[int], overrides: str = "", policy: str = "do_nothing"
) -> float:
    """Season profit / revenue (fixed costs are undistributed expenses, inside GOP)."""
    return mean(r.profit / r.revenue for r in (run(name, s, policy, overrides) for s in seeds))


def labour_share(name: str, seeds: Iterable[int], policy: str = "do_nothing") -> float:
    """Rooms-division (housekeeping + front desk) wages / rooms revenue."""
    rs = [run(name, s, policy) for s in seeds]
    return mean(sum(r.wages[d] for d in ROOMS_DIVISION) / r.room_revenue for r in rs)


def ooo_share(name: str, seeds: Iterable[int], overrides: str = "") -> float:
    """Mean share of rooms out of order at seating, at the starting headcount (do-nothing)."""
    return mean(
        mean(r.ooo_morning) / r.total_rooms
        for r in (run(name, s, "do_nothing", overrides) for s in seeds)
    )


def stat(name: str, key: str, seeds: Iterable[int], policy: str = "do_nothing") -> float:
    vals = [run(name, s, policy).stats[key] for s in seeds]
    vals = [v for v in vals if not math.isnan(v)]
    return mean(vals) if vals else float("nan")


def occupancy_adr(
    name: str, seeds: Iterable[int], policy: str = "do_nothing"
) -> tuple[float, float, float]:
    """(occupancy, ADR, ADR / mean comp rate) of `policy`."""
    cfg = load_scenario(name)
    occ, adr, ratio = [], [], []
    for s in seeds:
        r = run(name, s, policy)
        sold = sum(r.occupied)
        occ.append(sold / (r.total_rooms * len(r.occupied)))
        a = r.room_revenue / sold
        adr.append(a)
        comp = mean(market.comp_rate(cfg, s, n, n) for n in range(cfg.horizon_days))
        ratio.append(a / comp)
    return mean(occ), mean(adr), mean(ratio)


# Published Indian ranges beside the baselines (sources:
# published hotel-industry surveys): occupancy (HVS 2025), ADR in rupees (Horwath 2023
# grown by HVS's rates to 2025), GOP margin (FHRAI 2017-18 by category, Lemon Tree FY25; Goa's
# off-season and the aging property lower, J) and rooms-division labour / rooms revenue (J: 0.7-1.0
# staff a room, 40 % rooms division, Indian CTC). These are test bands, not only report columns:
# tests/calibration asserts the baselines' GOP, occupancy, ADR and labour share against them, and
# tests/policies/test_generated.py widens them for generated variants. Change one only with a
# recorded reason, as for any calibration band.
INDIA_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "goa_boutique_offseason": {
        "occupancy": (0.40, 0.60),
        "adr": (4000.0, 7000.0),
        "gop_margin": (0.10, 0.25),
        "labour_share": (0.03, 0.10),
    },
    "delhi_city_conference": {
        "occupancy": (0.70, 0.85),
        "adr": (6500.0, 10000.0),
        "gop_margin": (0.35, 0.45),
        "labour_share": (0.03, 0.10),
    },
    "udaipur_resort_peak": {
        "occupancy": (0.70, 0.90),
        "adr": (13000.0, 22000.0),
        "gop_margin": (0.40, 0.55),
        "labour_share": (0.03, 0.10),
    },
    "nagpur_aging_property": {
        "occupancy": (0.55, 0.75),
        "adr": (3000.0, 5500.0),
        "gop_margin": (0.15, 0.30),
        "labour_share": (0.03, 0.10),
    },
}


def benchmark_rows(name: str, seeds: Iterable[int]) -> list[dict[str, Any]]:
    """Each baseline's season KPIs (means over `seeds`), to set beside `INDIA_RANGES`."""
    seeds = list(seeds)
    rows = []
    for policy in ("do_nothing", "heuristic", "oracle"):
        occ, adr, _ = occupancy_adr(name, seeds, policy)
        rs = [run(name, s, policy) for s in seeds]
        rows.append(
            {
                "policy": policy,
                "occupancy": occ,
                "adr": adr,
                "revpar": mean(r.room_revenue / (r.total_rooms * len(r.occupied)) for r in rs),
                "gop_margin": gop_margin(name, seeds, policy=policy),
                "labour_share": labour_share(name, seeds, policy),
            }
        )
    return rows


def benchmark_markdown(name: str, rows: list[dict[str, Any]]) -> str:
    """A markdown table of `benchmark_rows` beside the scenario's `INDIA_RANGES`."""
    ranges = INDIA_RANGES[name]

    def pct(x: float) -> str:
        return f"{100 * x:.1f} %"

    def rs(x: float) -> str:
        return f"₹{x:,.0f}"

    def pct_range(k: str) -> str:
        lo, hi = ranges[k]
        return f"{100 * lo:.0f}-{100 * hi:.0f} %"

    lo, hi = ranges["adr"]
    spec = [
        ("Occupancy", "occupancy", pct_range("occupancy"), pct),
        ("ADR", "adr", f"₹{lo:,.0f}-{hi:,.0f}", rs),
        ("RevPAR", "revpar", "-", rs),
        ("GOP margin", "gop_margin", pct_range("gop_margin"), pct),
        ("Rooms labour / rooms revenue", "labour_share", pct_range("labour_share"), pct),
    ]
    by = {r["policy"]: r for r in rows}
    out = [
        f"| {name} | Indian range | do-nothing | heuristic | oracle |",
        "|---|---|---|---|---|",
    ]
    for label, key, rng, fmt in spec:
        cells = " | ".join(fmt(by[p][key]) for p in ("do_nothing", "heuristic", "oracle"))
        out.append(f"| {label} | {rng} | {cells} |")
    return "\n".join(out)


def premium_share(name: str, seeds: Iterable[int]) -> float:
    return mean(run(name, s).premium_nights / sum(run(name, s).occupied) for s in seeds)


def reference_bias(name: str, seeds: Iterable[int]) -> float:
    """Mean do-nothing (weighted) expected score minus the scenario's reference score q0."""
    q0 = load_scenario(name).reference_score
    return stat(name, "score_weighted_mean", seeds) - q0


def value_bias(name: str, seeds: Iterable[int], against: str = "clean_service_mean") -> float:
    """Do-nothing mean expected value sub-score minus mean(clean, service), or minus the stays'
    overall expected score (`against="stay_score_mean"`: cleanliness, condition and service)."""
    return stat(name, "value_mean", seeds) - stat(name, against, seeds)


def neglect_ratio(name: str, seeds: Iterable[int]) -> float:
    """Breakdowns with no maintenance staff (no PM) over breakdowns at the starting headcount."""
    a = sum(run(name, s, "maint0").breakdowns for s in seeds)
    b = sum(run(name, s).breakdowns for s in seeds)
    return a / b if b else float("inf")


def _marginal_cost(cfg: ScenarioConfig) -> float:
    """Cost of one more occupied room-night: variable cost + housekeeping + front desk (labour
    at straight time), with the departure share 1 / mean stay. The oracle's `room_night_cost` is
    the same formula on the hotel facts, whose wages are rounded to the paisa; this one uses the
    exact wages (the difference is under a paisa a room-night)."""
    p = cfg.params
    dep = 1 / guests.mean_los(cfg)
    hk = dep * p.clean_min_departure + (1 - dep) * p.clean_min_stayover
    fd = dep * p.fd_min_per_arrival
    return (
        p.variable_cost
        + (hk * p.wage_hourly["housekeeping"] + fd * p.wage_hourly["front_desk"]) / 60
    )


def soft_night_optimum(cfg: ScenarioConfig) -> tuple[float, int]:
    """The constant relative price x (BAR = x x comp) that maximises the expected margin over
    the soft nights (expected demand at market price under `SOFT_OCC` of the rooms; every night
    when fewer than `MIN_SOFT_NIGHTS` are soft), from the multinomial logit itself; returns (x,
    number of nights used). Cancellations scale revenue
    and cost alike, so they do not move the optimum; capacity does not bind on a soft night."""
    p = cfg.params
    mc = _marginal_cost(cfg)
    inside = 1 - p.outside_share_at_market
    mult = demand.start_lift(cfg)  # the steady state, as the warm-up runs
    nights: list[tuple[float, dict[str, float]]] = []
    every: list[tuple[float, dict[str, float]]] = []
    for n in range(cfg.horizon_days):
        comp = cfg.comp_base * market.known_index(cfg, n, 0, "market") ** p.comp_demand_exponent
        rn = {}
        for s in SEGMENTS:
            seg = cfg.segment(s)
            wd = cfg.weekday(n)
            sh = cfg.base_shoppers[s] * market.event_index(cfg, n) * seg.dow[wd]
            rn[s] = sh * seg.los_mean * (mult if s == "leisure" else 1.0)
        dem = sum(rn.values()) * inside
        every.append((comp, rn))
        if dem < SOFT_OCC * cfg.total_rooms:
            nights.append((comp, rn))
    if len(nights) < MIN_SOFT_NIGHTS:  # every night when fewer than 3 are soft
        nights = every
    diff = cfg.premium_differential
    gp = demand.guest_price
    best_x, best_v = 1.0, -math.inf
    for i in range(401):
        x = 0.5 + i * 0.0025
        v = 0.0
        for comp, rn in nights:
            bar = x * comp
            for s in SEGMENTS:
                c = cfg.segment(s).commission
                g = (gp(cfg.params, bar), gp(cfg.params, bar + diff))
                pr = demand.choice_probs(cfg, s, *g, comp, {"standard", "premium"})
                v += rn[s] * (
                    pr["standard"] * (bar * (1 - c) - mc)
                    + pr["premium"] * ((bar + diff) * (1 - c) - mc)
                )
        if v > best_v:
            best_x, best_v = x, v
    return best_x, len(nights)


MKT_SHARES: tuple[float, ...] = (0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.06)


def marketing_optimum(
    name: str, seeds: Iterable[int], overrides: str = ""
) -> tuple[float, dict[float, float]]:
    """The profit-maximising constant marketing budget as a share of rooms revenue: the heuristic
    at constant budgets of `MKT_SHARES` x the do-nothing daily rooms revenue (common random
    numbers across levels), scored on the mean raw score; a parabola through the best level and
    its neighbours refines the optimum. Returns (optimum share of the rooms revenue at that
    budget, {share: mean raw})."""
    seeds = list(seeds)
    cfg = load_scenario(name)
    base = (
        mean(run(name, s, "do_nothing", overrides).room_revenue for s in seeds) / cfg.horizon_days
    )
    raws: dict[float, float] = {}
    rev: dict[float, float] = {}
    for sh in MKT_SHARES:
        amt = round(sh * base)
        rs = [run(name, s, f"mkt:{amt}", overrides) for s in seeds]
        raws[sh] = mean(r.raw for r in rs)
        rev[sh] = mean(r.room_revenue for r in rs) / cfg.horizon_days
    xs = list(MKT_SHARES)
    i = max(range(len(xs)), key=lambda k: raws[xs[k]])
    if 0 < i < len(xs) - 1:
        x0, x1, x2 = xs[i - 1], xs[i], xs[i + 1]
        y0, y1, y2 = raws[x0], raws[x1], raws[x2]
        den = (x0 - x1) * (x0 - x2) * (x1 - x2)
        a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
        b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
        best = -b / (2 * a) if a < 0 else x1
        best = min(max(best, x0), x2)
    else:
        best = xs[i]
    # spend / rooms revenue at the optimum (rooms revenue rises with the spend)
    j = min(xs, key=lambda x: abs(x - best))
    return best * base / rev[j], raws


# ---------------------------------------------------------------------------- lever splits


def oracle_lead_split(name: str, seeds: Iterable[int]) -> dict[str, float]:
    """O - H by lever: the oracle's raw minus the oracle's with that lever's hook swapped back
    to the heuristic's (mean over seeds); plus 'total' (O - H)."""
    seeds = list(seeds)
    out = {
        lv: mean(run(name, s, "oracle").raw - run(name, s, f"oracle-{lv}").raw for s in seeds)
        for lv in LEVERS
    }
    out["total"] = mean(run(name, s, "oracle").raw - run(name, s, "heuristic").raw for s in seeds)
    return out


def pricing_share(split: dict[str, float]) -> float:
    """Pricing's share of the oracle's lead, over the positive lever contributions."""
    pos = sum(max(0.0, split[lv]) for lv in LEVERS)
    return max(0.0, split["prices"]) / pos if pos > 0 else 0.0


def _lever_of(env: HotelEnv, a: dict) -> str | None:
    tool = a.get("tool")
    if tool in LEVER_TOOLS:
        return LEVER_TOOLS[str(tool)]
    if tool == "respond_to_event":
        eid = (a.get("args") or {}).get("event_id")
        ev = next((e for e in env.sim.state.events if e.id == eid), None)
        if ev is None:
            return None
        return "groups" if ev.type == "group_request" else "complaints"
    return None


def replay(
    cfg: ScenarioConfig, seed: int, actions: list[tuple[int, dict]], drop: str | None
) -> float:
    """Replay (day, action) decisions open-loop, skipping the actions of lever `drop` (they take
    the absentee's setting: rack prices, no overbooking, the starting headcount and marketing,
    groups declined, complaints unanswered); returns the raw score."""
    env = HotelEnv(cfg, max_tool_calls_per_day=10_000, max_lookups_per_day=10_000)
    env.reset(seed)
    done = False
    for day, a in actions:
        while not done and env.sim.state.day < day:
            _, _, done, _, _ = env.step(action("end_day"))
        if done:
            break
        if a.get("tool") == "end_day" or (drop is not None and _lever_of(env, a) == drop):
            continue
        _, _, done, _, _ = env.step(a)
    while not done:
        _, _, done, _, _ = env.step(action("end_day"))
    return float(env.score()["raw"])


def lever_split(
    cfg: ScenarioConfig, seed: int, actions: list[tuple[int, dict]]
) -> dict[str, float]:
    """Score split by lever: for each lever, the raw score of the replayed
    decisions minus the replay with that lever's decisions dropped (the absentee's setting).
    Use it on a trajectory's decisions: `trajectory_actions(read_trajectory(path))`."""
    full = replay(cfg, seed, actions, None)
    out = {lv: full - replay(cfg, seed, actions, lv) for lv in LEVERS}
    out["total_vs_absentee"] = full - replay(cfg, seed, [], None)
    return out


def trajectory_actions(records: list[dict]) -> list[tuple[int, dict]]:
    """(day, action) of every step record of a trajectory (`trajectory.read_trajectory`)."""
    return [
        (int(r["day"]), {"tool": r["tool"], "args": r.get("args") or {}})
        for r in records
        if r.get("type") == "step" and r.get("tool")
    ]


def absentee_share(name: str, seeds: Iterable[int], key: str = "oracle") -> dict[str, float]:
    """Each lever's share of `key` - DN (the replay split of its decisions)."""
    seeds = list(seeds)
    acc = dict.fromkeys([*LEVERS, "total_vs_absentee"], 0.0)
    for s in seeds:
        r = run(name, s, key)
        sp = lever_split(scenario_config(name), s, r.actions)
        for k in acc:
            acc[k] += sp[k] / len(seeds)
    tot = acc["total_vs_absentee"]
    return {lv: acc[lv] / tot if tot else 0.0 for lv in LEVERS} | {"total": tot}


# ---------------------------------------------------------------------------- normalised score


# ------------------------------------------------------------------ paired statistics


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the regularised incomplete beta (Numerical Recipes, Lentz)."""
    tiny, qab, qap, qam = 1e-300, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_sf(t: float, df: int) -> float:
    """P(T > t) for Student's t with `df` degrees of freedom."""
    x = df / (df + t * t)
    tail = 0.5 * _betainc(df / 2.0, 0.5, x)
    return tail if t > 0 else 1.0 - tail


def paired_p(diffs: list[float]) -> float:
    """One-sided paired t p-value for mean(diffs) > 0."""
    n = len(diffs)
    m = statistics.fmean(diffs)
    sd = statistics.stdev(diffs)
    if sd == 0.0:
        return 0.0 if m > 0 else 1.0
    return t_sf(m / (sd / math.sqrt(n)), n - 1)


def holm(pvals: list[float], alpha: float = 0.05) -> list[bool]:
    """Holm step-down: which hypotheses are rejected at family-wise `alpha`."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    out = [False] * len(pvals)
    k = len(pvals)
    for rank, i in enumerate(order):
        if pvals[i] > alpha / (k - rank):
            break
        out[i] = True
    return out


def normalised(
    name: str, seeds: Iterable[int], key: str = "heuristic"
) -> tuple[float, float, float]:
    """(normalised score, SE, smallest detectable difference) over seeds: the ratio of mean gains
    (`scoring.normalise_over_seeds`)."""
    seeds = list(seeds)
    m, e = scoring.normalise_over_seeds(
        [run(name, s, key).raw for s in seeds],
        [run(name, s).raw for s in seeds],
        [run(name, s, "oracle").raw for s in seeds],
    )
    return m, e, MDD_Z * e


def degenerate_margins(name: str, seed: int = 0) -> dict[str, float]:
    """(H - D) / |H| per degenerate variant (positive = the variant loses)."""
    h = run(name, seed, "heuristic").raw
    return {k: (h - run(name, seed, k).raw) / abs(h) for k in DEGENERATES}


# ---------------------------------------------------------------------------- report


def report(name: str, n_seeds: int, full: bool = True) -> None:
    seeds = range(n_seeds)
    cfg = load_scenario(name)
    print(f"== {name} (seeds 0..{n_seeds - 1})")
    print(f"V = ₹{guests.guest_star_value(cfg):,.0f}/guest-star; q0 = {cfg.reference_score}")
    print(
        f"GOP margin DN {gop_margin(name, seeds):.3f}  H "
        f"{gop_margin(name, seeds, policy='heuristic'):.3f}  O "
        f"{gop_margin(name, seeds, policy='oracle'):.3f}"
    )
    print(f"rooms labour / rooms revenue (DN) {labour_share(name, seeds):.3f}")
    print(f"out of order (DN)          {ooo_share(name, seeds) * 100:.2f} %")
    for seg in SEGMENTS:
        print(
            f"{seg:<10} cancel {stat(name, f'cancel_{seg}', seeds) * 100:5.1f} %  late wash "
            f"{stat(name, f'late_wash_{seg}', seeds) * 100:4.2f} %  no-show "
            f"{stat(name, f'no_show_{seg}', seeds) * 100:4.2f} %"
        )
    print(
        f"effective shrink, sold-out nights: DN "
        f"{stat(name, 'effective_shrink', seeds) * 100:.2f} % "
        f"({mean(run(name, s).stats['sold_out_nights'] for s in seeds):.1f} nights); "
        f"heuristic {stat(name, 'effective_shrink', seeds, 'heuristic') * 100:.2f} % "
        f"({mean(run(name, s, 'heuristic').stats['sold_out_nights'] for s in seeds):.1f} nights)"
    )
    print(
        f"value bias {value_bias(name, seeds):+.3f} (against the overall score "
        f"{value_bias(name, seeds, 'stay_score_mean'):+.3f}); not worth the price "
        f"{stat(name, 'not_worth_share', seeds) * 100:.1f} %"
    )
    print(
        f"reference bias {reference_bias(name, seeds):+.4f} (DN mean score "
        f"{stat(name, 'score_weighted_mean', seeds):.4f})"
    )
    x, k = soft_night_optimum(cfg)
    print(f"soft-night optimum {x:.3f} x market ({k} soft nights)")
    print(f"agent-priced share {stat(name, 'agent_priced_share', seeds):.3f}")
    occ, adr, ratio = occupancy_adr(name, seeds)
    print(
        f"occupancy {occ:.3f}  ADR ₹{adr:,.0f} ({ratio:.3f} x comp)  premium share "
        f"{premium_share(name, seeds):.3f}"
    )
    print(
        f"ADR H ₹{occupancy_adr(name, seeds, 'heuristic')[1]:,.0f}  O "
        f"₹{occupancy_adr(name, seeds, 'oracle')[1]:,.0f}"
    )
    print(
        f"walks/season DN {mean(run(name, s).walks for s in seeds):.1f}  H "
        f"{mean(run(name, s, 'heuristic').walks for s in seeds):.1f}  O "
        f"{mean(run(name, s, 'oracle').walks for s in seeds):.1f}"
    )
    print(f"breakdown neglect ratio {neglect_ratio(name, seeds):.2f}")
    for s in seeds:
        print(
            f"seed {s}: DN {run(name, s).raw:,.0f}  H {run(name, s, 'heuristic').raw:,.0f}  "
            f"O {run(name, s, 'oracle').raw:,.0f}"
        )
    m, e, mdd = normalised(name, seeds)
    print(f"heuristic normalised {m:.3f} +- {e:.3f} (MDD {mdd:.3f})")
    if not full:
        return
    opt, raws = marketing_optimum(name, seeds)
    print(
        f"marketing optimum {opt * 100:.2f} % of rooms revenue  "
        + " ".join(f"{k * 100:g}%:{v:,.0f}" for k, v in raws.items())
    )
    split = oracle_lead_split(name, seeds)
    print(
        "O-H by lever: "
        + "  ".join(f"{k} {v:,.0f}" for k, v in split.items())
        + f"  pricing share {pricing_share(split) * 100:.1f} %"
    )
    sh = absentee_share(name, seeds)
    print(
        "O-DN share by lever: "
        + "  ".join(
            f"{k} {v * 100:.1f} %" if k != "total" else f"total {v:,.0f}" for k, v in sh.items()
        )
    )
    print(
        "degenerate margins (seed 0): "
        + "  ".join(f"{k} {v * 100:.2f} %" for k, v in degenerate_margins(name).items())
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--scenario", choices=PUBLIC, action="append")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--quick", action="store_true", help="skip the sweeps and lever splits")
    ap.add_argument(
        "--benchmark", action="store_true", help="print each baseline's KPIs beside Indian ranges"
    )
    args = ap.parse_args()
    for name in args.scenario or PUBLIC:
        if args.benchmark:
            print(benchmark_markdown(name, benchmark_rows(name, range(args.seeds))) + "\n")
        else:
            report(name, args.seeds, full=not args.quick)


if __name__ == "__main__":
    main()
