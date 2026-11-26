"""The heuristic baseline: public information only, one
overridable hook per lever, frozen before the scenarios are tuned."""

from __future__ import annotations

import math
import random
from typing import cast

import pytest

from hotel_rl_env.env import HotelEnv
from hotel_rl_env.policies.base import DoNothingPolicy
from hotel_rl_env.policies.heuristic import (
    PRICE_STEPS,
    DayContext,
    HeuristicPolicy,
    complaint_tone,
    expected_shift_cost,
    gst_snap,
    newsvendor_capacity,
    newsvendor_fte,
)
from hotel_rl_env.policies.runner import run_policy
from hotel_rl_env.sim.labour import SHIFTS_PER_FTE_DAY

PUBLIC = (
    "goa_boutique_offseason",
    "delhi_city_conference",
    "udaipur_resort_peak",
    "nagpur_aging_property",
)
SCEN = "goa_boutique_offseason"
PREMIUM, FLOOR = 1.5, 0.75

# ---------------------------------------------------------------------------- fixtures


def _facts(rooms: int = 40, cap: int = 4) -> dict:
    return {
        "horizon_days": 45,
        "rooms": {"standard": rooms - 10, "premium": 10},
        "bar_bounds": [50.0, 250.0],
        "overbook_cap_rooms": cap,
        "marketing_max_daily": 400.0,
        "commission": {"leisure": 0.15, "corporate": 0.0},
        "tax": {"gst_threshold": 7500.0, "gst_at_or_below": 0.0, "gst_above": 0.0},
        "costs": {"variable_per_occupied_room_night": 13.0},
        "pay_rules": {
            "wage_hourly": {"housekeeping": 21.2, "front_desk": 20.8, "maintenance": 26.3},
            "shift_hours": 8,
            "paid_floor": FLOOR,
            "premium_rate": PREMIUM,
            "hire_lead_days": 10,
            "recruit_cost": 1500.0,
            "release_days_pay": 5,
        },
        "groups": {"ancillary_margin": 0.3},
    }


def _row(
    night: int,
    occ: float,
    comp: float = 100.0,
    bar: float = 100.0,
    on_books: dict | None = None,
    rooms: int = 40,
    limit: int = 0,
    blocks: int = 0,
) -> dict:
    ob = {"leisure": 0, "corporate": 0, "group": 0, **(on_books or {})}
    return {
        "night": night,
        "bar": bar,
        "comp_rate": comp,
        "on_books": ob,
        "on_books_total": sum(ob.values()),
        "group_block_rooms": blocks,
        "forecast_demand": occ * rooms,
        "forecast_to_come": 0.0,
        "forecast_occupancy": occ,
        "overbook_limit": limit,
    }


def _ctx(rows: list[dict], *, day: int = 0, horizon: int = 45, **kw: object) -> DayContext:
    facts = cast(dict, kw.pop("facts", None) or _facts())
    base: dict = {
        "day": day,
        "horizon": horizon,
        "facts": facts,
        "forecast": {r["night"]: r for r in rows},
        "rooms_in_service": dict(facts["rooms"]),
        "operations": {"departments": {}, "rooms": {"out_of_order": []}},
        "inbox": {"open": []},
        "settings": {"marketing_budget": 50.0},
        "last_season": {"late_wash": {"leisure": 0.03, "corporate": 0.06}},
        "start_marketing": 50.0,
    }
    base.update(kw)
    return DayContext(**base)


# ---------------------------------------------------------------------------- hooks


HOOKS = (
    "plan_day",
    "plan_events",
    "on_group_request",
    "on_complaint",
    "plan_headcount",
    "headcount_target",
    "plan_overbooking",
    "plan_marketing",
    "plan_prices",
    "make_context",
)


def test_hooks_exist_and_are_overridable() -> None:
    for hook in HOOKS:
        assert callable(getattr(HeuristicPolicy, hook)), hook

    class MaxPrice(HeuristicPolicy):
        name = "always_max_price"

        def plan_prices(self, ctx: DayContext, budget: int) -> list[dict]:
            hi = ctx.facts["bar_bounds"][1]
            changes = [{"from_night": ctx.day, "to_night": ctx.horizon - 1, "bar": hi}]
            return [{"tool": "set_prices", "args": {"changes": changes}}]

    env = HotelEnv(SCEN)
    obs, _ = env.reset(0)
    pol = MaxPrice()
    done = False
    while not done:
        obs, _, done, _, info = env.step(pol.act(obs, env))
        assert not info["invalid_action"]
    assert env.sim.view_settings()["bar"][-1] == env.sim.view_hotel_facts()["bar_bounds"][1]


def test_context_demand_reads_are_overridable() -> None:
    """The oracle substitutes true values by overriding the context's demand reads."""

    class Busy(DayContext):
        def occupancy(self, night: int) -> float:
            return 2.0

    rows = [_row(n, 0.3) for n in range(30)]
    ctx = _ctx(rows)
    busy = Busy(**{f: getattr(ctx, f) for f in ctx.__dataclass_fields__})
    pol = HeuristicPolicy()
    assert pol.target_bar(ctx, 0) == 92.0
    assert pol.target_bar(busy, 0) == 118.0


# ---------------------------------------------------------------------------- prices


@pytest.mark.parametrize(
    ("occ", "bar"),
    [
        (0.2, 92.0),
        (0.4999, 92.0),
        (0.5, 97.0),
        (0.69, 97.0),
        (0.7, 100.0),
        (0.849, 100.0),
        (0.85, 108.0),
        (0.949, 108.0),
        (0.95, 118.0),
        (1.6, 118.0),
    ],
)
def test_prices_follow_the_step_table(occ: float, bar: float) -> None:
    ctx = _ctx([_row(0, occ, comp=100.0, bar=10.0)])
    assert HeuristicPolicy().target_bar(ctx, 0) == bar


def test_step_table_values_are_the_brief() -> None:
    assert (
        (0.5, 0.92),
        (0.7, 0.97),
        (0.85, 1.0),
        (0.95, 1.08),
        (math.inf, 1.18),
    ) == PRICE_STEPS


def test_plan_prices_is_one_batch_over_30_nights_in_runs() -> None:
    occs = [0.4] * 10 + [0.9] * 10 + [1.2] * 15  # 35 nights; only 30 are priced
    rows = [_row(n, o, comp=150.0, bar=150.0) for n, o in enumerate(occs)]
    acts = HeuristicPolicy().plan_prices(_ctx(rows), budget=5)
    assert len(acts) == 1 and acts[0]["tool"] == "set_prices"
    assert acts[0]["args"]["changes"] == [
        {"from_night": 0, "to_night": 9, "bar": 138.0},
        {"from_night": 10, "to_night": 19, "bar": 162.0},
        {"from_night": 20, "to_night": 29, "bar": 177.0},
    ]


def test_plan_prices_clips_to_bounds_skips_unchanged_and_respects_budget() -> None:
    rows = [_row(0, 1.5, comp=240.0, bar=250.0), _row(1, 0.6, comp=100.0, bar=97.0)]
    pol = HeuristicPolicy()
    assert pol.plan_prices(_ctx(rows), budget=3) == []  # 240 x 1.18 clips to 250; 97 unchanged
    rows[1]["bar"] = 120.0
    acts = pol.plan_prices(_ctx(rows), budget=3)
    assert acts[0]["args"]["changes"] == [{"from_night": 1, "to_night": 1, "bar": 97.0}]
    assert pol.plan_prices(_ctx(rows), budget=0) == []


# ---------------------------------------------------------------------------- overbooking


def test_overbooking_on_sold_out_nights_from_the_late_wash() -> None:
    ob = {"leisure": 50, "corporate": 40, "group": 10}  # 1.5 + 2.4 = 3.9 -> floor(3.4) = 3
    rows = [
        _row(0, 1.2, on_books=ob),
        _row(1, 0.99, on_books=ob),  # not forecast sold out
        _row(2, 1.0, on_books={"leisure": 20}),  # 0.6 -> floor(0.1) = 0
        _row(3, 1.4, on_books={"leisure": 100, "corporate": 100}, limit=1),  # 9 -> cap 4
    ]
    acts = HeuristicPolicy().plan_overbooking(_ctx(rows))
    assert acts == [
        {
            "tool": "set_overbooking",
            "args": {
                "changes": [
                    {"from_night": 0, "to_night": 0, "rooms": 3},
                    {"from_night": 3, "to_night": 3, "rooms": 4},
                ]
            },
        }
    ]


def test_overbooking_credits_the_refill_of_late_cancellations() -> None:
    """Bug fix: the cancellation part of the late wash is refilled by the shoppers
    of the last 3 days (last season's pickup curve), up to the forecast demand beyond the rooms;
    the no-show part never is."""
    last = {
        "late_wash": {"leisure": 0.03, "corporate": 0.06},
        "pickup_curve": {"0": 1.0, "3": 0.8},  # 20 % of a night's rooms book in the last 3 days
        "cancellations": {
            "leisure": {"0-3": {"bookings": 50, "no_show_rate": 0.01, "cancel_rate": 0.1}},
            "corporate": {"0-3": {"bookings": 50, "no_show_rate": 0.015, "cancel_rate": 0.1}},
        },
    }
    ob = {"leisure": 50, "corporate": 40}  # no-shows 0.5 + 0.6 = 1.1; cancels 1.0 + 1.8 = 2.8
    rows = [
        _row(0, 1.0, on_books=ob),  # refill min(8, 0) = 0: 3.9 -> 3
        _row(1, 1.05, on_books=ob),  # refill min(8.4, 2) = 2: 1.1 + 0.8 = 1.9 -> 1
        _row(2, 1.2, on_books=ob),  # refill min(9.6, 8) = 8: 1.1 -> 0
    ]
    pol = HeuristicPolicy()
    ctx = _ctx(rows, last_season=last)
    assert [pol.overbook_target(ctx, n) for n in range(3)] == [3, 1, 0]


def test_overbooking_without_last_season_is_zero() -> None:
    rows = [_row(0, 1.2, on_books={"leisure": 50}, limit=2)]
    acts = HeuristicPolicy().plan_overbooking(_ctx(rows, last_season=None))
    assert acts[0]["args"]["changes"] == [{"from_night": 0, "to_night": 0, "rooms": 0}]


# ---------------------------------------------------------------------------- marketing


def test_marketing_is_a_revenue_share_when_soft() -> None:
    # 14 nights at 60 % of 40 rooms x ₹100 = ₹2,400 a night; 1.5 % = ₹36 a day.
    rows = [_row(n, 0.6) for n in range(20)]
    acts = HeuristicPolicy().plan_marketing(_ctx(rows))
    assert acts == [{"tool": "set_marketing_budget", "args": {"daily_amount": 36.0}}]


def test_marketing_returns_to_the_starting_budget_when_busy() -> None:
    rows = [_row(n, 0.9) for n in range(20)]
    settings = {"marketing_budget": 36.0}
    acts = HeuristicPolicy().plan_marketing(_ctx(rows, settings=settings, start_marketing=50.0))
    assert acts == [{"tool": "set_marketing_budget", "args": {"daily_amount": 50.0}}]
    assert HeuristicPolicy().plan_marketing(_ctx(rows)) == []  # already at 50


def test_marketing_caps_sold_out_nights_at_the_rooms() -> None:
    rows = [_row(n, 1.5 if n == 0 else 0.5) for n in range(14)]  # mean 0.571 < 0.85
    acts = HeuristicPolicy().plan_marketing(_ctx(rows))
    # revenue: 1 x 40 x 100 + 13 x 20 x 100 = 30,000 over 14 nights; 1.5 % / 14 = 32.14 -> 32
    assert acts[0]["args"]["daily_amount"] == 32.0


# ---------------------------------------------------------------------------- staffing


def _brute_fte(work: list[float]) -> int:
    best = min(
        range(0, 60),
        key=lambda n: (
            round(expected_shift_cost(work, n * SHIFTS_PER_FTE_DAY, PREMIUM, FLOOR), 9),
            n,
        ),
    )
    return best


def test_newsvendor_capacity_solves_the_spec_equation() -> None:
    rng = random.Random(3)
    work = [rng.uniform(4.0, 10.0) for _ in range(2000)]
    c = newsvendor_capacity(work, PREMIUM, FLOOR)
    over = sum(w > c for w in work) / len(work)
    under = sum(w < FLOOR * c for w in work) / len(work)
    assert over * (PREMIUM - 1) == pytest.approx(under * FLOOR, abs=0.01)
    assert 4.0 < c < 10.0


def test_newsvendor_fte_minimises_expected_cost() -> None:
    rng = random.Random(7)
    for _ in range(200):
        n = rng.randint(1, 21)
        mid = rng.uniform(0.0, 12.0)
        work = [max(0.0, rng.gauss(mid, rng.uniform(0.0, 3.0))) for _ in range(n)]
        assert newsvendor_fte(work, PREMIUM, FLOOR) == _brute_fte(work), work


def test_newsvendor_constant_work_staffs_just_above_it() -> None:
    assert newsvendor_fte([3.0] * 21, PREMIUM, FLOOR) == math.ceil(3.0 / SHIFTS_PER_FTE_DAY)
    assert newsvendor_fte([0.0] * 21, PREMIUM, FLOOR) == 0
    assert newsvendor_fte([], PREMIUM, FLOOR) == 0


def test_newsvendor_respects_the_premium_rate() -> None:
    """A dearer premium buys more straight-time capacity, never less."""
    rng = random.Random(1)
    work = [rng.uniform(2.0, 9.0) for _ in range(21)]
    low = newsvendor_capacity(work, 1.25, FLOOR)
    high = newsvendor_capacity(work, 1.5, FLOOR)
    assert low <= high


def _ops(dept: str, approved: int, filled: int, need: list[float], pending: int = 0) -> dict:
    d = {
        "approved": approved,
        "filled": filled,
        "pending_start_days": [10] * pending,
        "need_shifts_by_night": {str(n): w for n, w in enumerate(need)},
    }
    if dept == "maintenance":
        d["pm_shifts_to_stay_current"] = 0.0
    others = {
        k: {
            "approved": 0,
            "filled": 0,
            "pending_start_days": [],
            "need_shifts_by_night": {str(n): 0.0 for n in range(len(need))},
            "pm_shifts_to_stay_current": 0.0,
        }
        for k in ("housekeeping", "front_desk", "maintenance")
    }
    others[dept] = d
    return {"departments": others, "rooms": {"out_of_order": []}}


def test_headcount_hires_to_the_newsvendor_point() -> None:
    need = [6.0] * 21  # 6 shifts a day -> ceil(6 / (6/7)) = 7 FTE (six shifts a week each)
    ctx = _ctx([], operations=_ops("housekeeping", 4, 4, need))
    pol = HeuristicPolicy()
    assert pol.headcount_target(ctx, "housekeeping") == 7
    assert pol.plan_headcount(ctx) == [
        {"tool": "set_headcount", "args": {"department": "housekeeping", "approved": 7}}
    ]


def test_headcount_does_not_hire_when_the_hire_starts_after_the_season() -> None:
    need = [6.0] * 5
    ctx = _ctx([], day=40, horizon=45, operations=_ops("housekeeping", 4, 4, need))
    assert HeuristicPolicy().plan_headcount(ctx) == []


def test_headcount_releases_only_when_it_pays_back() -> None:
    need = [1.5] * 21  # target 2 FTE: one (6/7 shift a day) leaves 0.64 at premium
    pol = HeuristicPolicy()
    long = _ctx([], day=0, horizon=45, operations=_ops("housekeeping", 6, 6, need))
    assert pol.headcount_target(long, "housekeeping") == 2
    assert pol.plan_headcount(long) == [
        {"tool": "set_headcount", "args": {"department": "housekeeping", "approved": 2}}
    ]
    # Two days left: a week's release pay is more than two days of idle floor hours.
    short = _ctx([], day=43, horizon=45, operations=_ops("housekeeping", 6, 6, need[:2]))
    assert pol.plan_headcount(short) == []


def test_release_pay_comes_from_the_facts_release_days() -> None:
    """25 days left, 6 filled against a 2-FTE target: 5 days' pay per release pays back,
    26 days' pay (one month in lieu of notice) does not."""
    need = [1.5] * 21
    pol = HeuristicPolicy()
    ops = _ops("housekeeping", 6, 6, need)
    five = _ctx([], day=20, horizon=45, operations=ops)
    assert pol.plan_headcount(five) == [
        {"tool": "set_headcount", "args": {"department": "housekeeping", "approved": 2}}
    ]
    facts = _facts()
    facts["pay_rules"]["release_days_pay"] = 26
    month = _ctx([], day=20, horizon=45, operations=_ops("housekeeping", 6, 6, need), facts=facts)
    assert pol.plan_headcount(month) == []


def test_maintenance_adds_pm_capacity_to_the_repair_point() -> None:
    """PM runs only in spare straight time, so its shifts sit on top of the repair need."""
    ops = _ops("maintenance", 2, 2, [0.6] * 21)
    ops["departments"]["maintenance"]["pm_shifts_to_stay_current"] = 0.35
    ctx = _ctx([], day=10, operations=ops)
    pol = HeuristicPolicy()
    assert ctx.need_shifts("maintenance") == pytest.approx([0.6] * 21)
    assert newsvendor_fte([0.6] * 21, PREMIUM, FLOOR) == 1
    assert pol.headcount_target(ctx, "maintenance") == 2  # ceil(0.95 / (6/7))
    ops["departments"]["maintenance"]["need_shifts_by_night"] = {str(n): 0.0 for n in range(21)}
    ops["departments"]["maintenance"]["pm_shifts_to_stay_current"] = 0.1
    assert pol.headcount_target(ctx, "maintenance") == 1
    assert pol.plan_headcount(ctx) == [
        {"tool": "set_headcount", "args": {"department": "maintenance", "approved": 1}}
    ]


def test_maintenance_waits_for_a_week_of_repair_history() -> None:
    ops = _ops("maintenance", 6, 6, [0.0] * 21)
    pol = HeuristicPolicy()
    assert pol.plan_headcount(_ctx([], day=6, operations=ops)) == []
    assert pol.plan_headcount(_ctx([], day=7, operations=ops)) != []


# ---------------------------------------------------------------------------- inbox


def _group(nights: dict[int, int], offered: float = 87.0, ancillary: float = 40.0) -> dict:
    return {
        "id": "E7",
        "type": "group_request",
        "text": "Group request ...",
        "params": {
            "nights": {str(n): r for n, r in nights.items()},
            "offered": offered,
            "ancillary": ancillary,
            "cutoff_day": min(nights) - 14,
        },
    }


def _respond(option: str, amount: float | None = None, eid: str = "E7") -> dict:
    args: dict = {"event_id": eid, "option": option}
    if amount is not None:
        args["amount"] = amount
    return {"tool": "respond_to_event", "args": args}


def test_group_accepted_when_it_displaces_nothing() -> None:
    rows = [_row(n, 0.5) for n in range(30)]
    act = HeuristicPolicy().on_group_request(_ctx(rows), _group({20: 5, 21: 5}))
    assert act == _respond("accept")


def test_group_declined_when_displacement_outweighs_it() -> None:
    # 80 % forecast (32 of 40) + 8 group rooms -> 0 displaced... use a full house instead:
    rows = [_row(n, 1.2, comp=200.0) for n in range(30)]
    ctx = _ctx(rows)
    # The block's mean occupancy is above 85 %, so the rule asks +10 %; still worth less than
    # the displaced transient margin at 200 x 1.18 -> decline.
    act = HeuristicPolicy().on_group_request(ctx, _group({20: 5}, offered=80.0, ancillary=0.0))
    assert act == _respond("decline")


def test_group_countered_at_ten_percent_on_compressed_nights() -> None:
    rows = [_row(n, 0.9, comp=100.0) for n in range(30)]
    # 36 forecast + 4 block = 40 = rooms: nothing displaced; nights above 85 % -> counter.
    act = HeuristicPolicy().on_group_request(_ctx(rows), _group({20: 4, 21: 4}, offered=87.0))
    assert act == _respond("counter", 95.7)


def test_group_declined_when_it_does_not_fit() -> None:
    # Standard rooms 30, on the books 28 + block 8 > 30 + limit 0: the env would reject it.
    rows = [_row(n, 0.3, on_books={"leisure": 28}) for n in range(30)]
    act = HeuristicPolicy().on_group_request(_ctx(rows), _group({20: 8}))
    assert act == _respond("decline")


def test_two_groups_on_the_same_nights_share_the_rooms() -> None:
    rows = [_row(n, 0.3, on_books={"leisure": 20}) for n in range(30)]
    ev1 = _group({20: 6})
    ev2 = {**_group({20: 6}), "id": "E8"}
    ctx = _ctx(rows, inbox={"open": [ev1, ev2]})
    acts = HeuristicPolicy().plan_events(ctx)
    assert acts == [_respond("accept"), _respond("decline", eid="E8")]


def test_group_worth_counts_held_rooms() -> None:
    """Rooms held by a group the morning's plan already took count as taken: a second block on
    the same night displaces the transient demand the first left room for (as the oracle has it).
    At 85 % forecast (34 of 40 rooms), one 4-room block displaces nothing; after another holds 4,
    it displaces 2."""
    rows = [_row(n, 0.85, comp=100.0) for n in range(30)]
    ev = _group({20: 4}, offered=90.0)
    h = HeuristicPolicy()
    alone = h.group_worth(_ctx(rows), {20: 4}, 90.0, ev)
    assert h.group_worth(_ctx(rows, held={21: 4}), {20: 4}, 90.0, ev) == alone
    assert h.group_worth(_ctx(rows, held={20: 4}), {20: 4}, 90.0, ev) < alone


@pytest.mark.parametrize(
    ("cue", "tone"),
    [
        ("A small thing, but worth passing on.", "mild"),
        ("Not a big deal, though I was a little disappointed.", "mild"),
        ("Just a note for the manager.", "mild"),
        ("I am unhappy and expected much better for the price.", "moderate"),
        ("This was not acceptable and I would like it looked into.", "moderate"),
        ("I am disappointed and considering not returning.", "moderate"),
        ("This was the worst stay I have had and I want something done.", "severe"),
        ("I am furious; this was completely unacceptable.", "severe"),
        ("I will be telling everyone and posting a review.", "severe"),
    ],
)
def test_complaint_tone_cues(cue: str, tone: str) -> None:
    text = f"Guest complaint about booking 12 (2 nights, ₹3,000 paid). {cue}"
    assert complaint_tone(text) == tone


@pytest.mark.parametrize(
    ("cue", "expected"),
    [
        ("Just a note for the manager.", _respond("apologize", eid="E9")),
        ("I am disappointed and considering not returning.", _respond("refund", 99.99, "E9")),
        ("I am furious; this was completely unacceptable.", _respond("refund", 199.99, "E9")),
    ],
)
def test_complaint_responses(cue: str, expected: dict) -> None:
    ev = {
        "id": "E9",
        "type": "complaint",
        "text": f"Guest complaint about booking 12 (2 nights, ₹3,330 paid). {cue}",
        "params": {"booking_id": 12, "stay_value": 333.32},
    }
    assert HeuristicPolicy().on_complaint(_ctx([]), ev) == expected


def test_complaint_with_no_stay_value_is_apologised() -> None:
    ev = {
        "id": "E9",
        "type": "complaint",
        "text": "Guest complaint ... I am furious; this was completely unacceptable.",
        "params": {"booking_id": 12, "stay_value": 0.0},
    }
    assert HeuristicPolicy().on_complaint(_ctx([]), ev) == _respond("apologize", eid="E9")


# ---------------------------------------------------------------------------- whole seasons


def test_heuristic_reads_no_oracle_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(self: object) -> dict:
        raise AssertionError("the heuristic must not read the oracle view")

    monkeypatch.setattr(HotelEnv, "oracle_view", boom)
    monkeypatch.setattr("hotel_rl_env.sim.engine.Simulation.oracle_view", boom)
    res = run_policy(HeuristicPolicy(), "delhi_city_conference", 0)
    assert res.diagnostics["invalid_actions"] == 0


@pytest.mark.parametrize("scenario", PUBLIC)
def test_every_action_is_valid_over_a_season(scenario: str) -> None:
    env = HotelEnv(scenario)
    obs, _ = env.reset(0)
    pol = HeuristicPolicy()
    done = False
    tools: set[str] = set()
    while not done:
        act = pol.act(obs, env)
        tools.add(act["tool"])
        obs, _, done, _, info = env.step(act)
        assert not info["invalid_action"], (scenario, act, obs.text)
    d = env.score()["diagnostics"]
    assert d["invalid_actions"] == 0
    assert d["auto_end_days"] == 0
    assert {"set_prices", "set_headcount", "end_day"} <= tools


def test_policy_is_reusable_and_deterministic() -> None:
    pol = HeuristicPolicy()
    a = run_policy(pol, SCEN, 0).raw
    b = run_policy(pol, SCEN, 0).raw
    assert a == b


def test_respects_a_lower_tool_call_cap() -> None:
    res = run_policy(HeuristicPolicy(), "delhi_city_conference", 0, max_tool_calls_per_day=3)
    assert res.diagnostics["auto_end_days"] == 0
    assert res.diagnostics["invalid_actions"] == 0


def test_do_nothing_only_ends_days() -> None:
    env = HotelEnv(SCEN)
    obs, _ = env.reset(0)
    pol = DoNothingPolicy()
    done = False
    while not done:
        act = pol.act(obs, env)
        assert act == {"tool": "end_day", "args": {}}
        obs, _, done, _, _ = env.step(act)


# ---------------------------------------------------------------- GST threshold

TAX_ON = {"gst_threshold": 7500.0, "gst_at_or_below": 0.05, "gst_above": 0.18}
TAX_FLAT = {"gst_threshold": 7500.0, "gst_at_or_below": 0.0, "gst_above": 0.0}


def test_gst_snap_prices_at_the_threshold_inside_the_band() -> None:
    assert gst_snap(7800, TAX_ON, 0.8) == 7500
    assert gst_snap(7501, TAX_ON, 0.0) == 7500
    assert gst_snap(8428, TAX_ON, 0.9) == 7500  # 7500 x 1.18 / 1.05 = 8428.57


def test_gst_snap_leaves_prices_outside_the_band_or_on_a_full_night() -> None:
    assert gst_snap(7800, TAX_ON, 0.97) == 7800  # top price step: the night is nearly full
    assert gst_snap(8500, TAX_ON, 0.8) == 8500  # above the band the higher slab is worth it
    assert gst_snap(7500, TAX_ON, 0.8) == 7500
    assert gst_snap(7000, TAX_ON, 0.8) == 7000
    assert gst_snap(7800, TAX_FLAT, 0.8) == 7800  # no GST, no kink


def test_target_bar_applies_the_gst_snap() -> None:
    facts = _facts()
    facts["bar_bounds"] = [3000.0, 20000.0]
    facts["tax"] = TAX_ON
    ctx = _ctx([_row(3, occ=0.8, comp=7800.0)], facts=facts)  # step 1.0 at 0.8 -> 7800
    assert HeuristicPolicy().target_bar(ctx, 3) == 7500.0
