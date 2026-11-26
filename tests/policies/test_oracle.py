"""The oracle: the heuristic plus only the hooks that
hidden information improves, so the oracle-heuristic gap is an information gap."""

from __future__ import annotations

import math

import pytest

from hotel_rl_env.config import load_scenario
from hotel_rl_env.env import HotelEnv, Observation
from hotel_rl_env.policies.heuristic import DayContext, HeuristicPolicy
from hotel_rl_env.policies.oracle import (
    ORACLE_PRICE_HI,
    ORACLE_PRICE_LO,
    ORACLE_PRICE_STEPS,
    OracleDayContext,
    OraclePolicy,
    marketing_spend,
    newsvendor_overbook,
    price_grid,
)
from hotel_rl_env.policies.runner import run_policy
from hotel_rl_env.sim import events, guests

PUBLIC = (
    "goa_boutique_offseason",
    "delhi_city_conference",
    "udaipur_resort_peak",
    "nagpur_aging_property",
)


def _advance(env: HotelEnv, obs: Observation, day: int) -> Observation:
    while obs.day < day:
        obs, *_ = env.step({"tool": "end_day", "args": {}})
    return obs


def _env_at(scenario: str, seed: int, day: int) -> tuple[HotelEnv, Observation]:
    env = HotelEnv(scenario)
    obs, _ = env.reset(seed)
    return env, _advance(env, obs, day)


def _env_with_group(
    scenario: str = "goa_boutique_offseason", seed: int = 0
) -> tuple[HotelEnv, dict]:
    """The first open group request of the season that fits the hotel."""
    env = HotelEnv(scenario)
    obs, _ = env.reset(seed)
    pol = OraclePolicy()
    for _ in range(env.sim.horizon - 1):
        ctx = _octx(pol, env)
        for e in env.sim.view_inbox()["open"]:
            if e["type"] != "group_request":
                continue
            nights = {int(n): int(r) for n, r in e["params"]["nights"].items()}
            if pol._group_fits(ctx, nights):
                return env, e
        obs, *_ = env.step({"tool": "end_day", "args": {}})
    raise AssertionError("no group request that fits in the season")


def _octx(pol: OraclePolicy, env: HotelEnv) -> OracleDayContext:
    obs = Observation(kind="briefing", day=env.sim.state.day, text="", data={})
    ctx = pol.context(obs, env)
    assert isinstance(ctx, OracleDayContext)
    return ctx


# ---------------------------------------------------------------------------- pure helpers


def test_price_grid_adds_in_range_extras_in_order() -> None:
    grid = price_grid(7000.0, (3500.0, 17500.0), extra=(7500.0, 5700.0, 20000.0, 1000.0))
    assert 7500.0 in grid and 5700.0 in grid
    assert 20000.0 not in grid and 1000.0 not in grid  # outside the grid's span
    assert grid == sorted(set(grid))
    assert price_grid(7000.0, (3500.0, 17500.0)) == [p for p in grid if p not in (7500, 5700)]


def test_price_grid_is_40_steps_from_0_6_to_1_6_comp() -> None:
    assert (ORACLE_PRICE_LO, ORACLE_PRICE_HI, ORACLE_PRICE_STEPS) == (0.6, 1.6, 40)
    grid = price_grid(100.0, (50.0, 250.0))
    assert grid[0] == 60.0 and grid[-1] == 160.0
    assert len(grid) == 41 and grid == sorted(grid)
    assert price_grid(100.0, (80.0, 120.0))[0] == 80.0  # clipped to the BAR bounds
    assert price_grid(100.0, (80.0, 120.0))[-1] == 120.0


def test_newsvendor_overbook_balances_empty_rooms_against_walks() -> None:
    # Cheap walks -> overbook up to the cap; walks dearer than any room -> never overbook.
    assert newsvendor_overbook(5.0, under=100.0, over=1.0, cap=4) == 4
    assert newsvendor_overbook(5.0, under=1.0, over=1e6, cap=4) == 0
    assert newsvendor_overbook(0.0, under=100.0, over=100.0, cap=4) == 0
    # Critical ratio 0.5 on Poisson(4): the largest k with P(X >= k) >= 0.5 is 4.
    assert newsvendor_overbook(4.0, under=100.0, over=100.0, cap=10) == 4
    # More expensive walks never raise the limit.
    ks = [newsvendor_overbook(4.0, 150.0, w, 10) for w in (50, 200, 500, 2000)]
    assert ks == sorted(ks, reverse=True)


def test_newsvendor_never_goes_below_zero() -> None:
    # No k >= 1 meets the ratio (few washes, dear walks): the limit is 0, never a hold-back.
    assert newsvendor_overbook(0.3, under=100.0, over=1000.0, cap=5) == 0
    assert newsvendor_overbook(1.3, under=150.0, over=500.0, cap=10) >= 0
    assert newsvendor_overbook(5.0, under=0.0, over=1.0, cap=4) == 0


def test_marketing_spend_sets_the_marginal_margin_to_one() -> None:
    gain, lift, scale = 5000.0, 0.25, 150.0
    x = marketing_spend(gain, lift, scale)
    assert gain * lift / scale * math.exp(-x / scale) == pytest.approx(1.0)
    assert marketing_spend(100.0, lift, scale) == 0.0  # the first rupee does not pay
    assert marketing_spend(gain, 0.0, scale) == 0.0  # once a ZeroDivisionError
    assert marketing_spend(gain, lift, 0.0) == 0.0
    assert marketing_spend(0.0, lift, scale) == 0.0


# ---------------------------------------------------------------------------- the context


def test_context_reads_true_demand_including_unknown_shocks() -> None:
    # delhi_city_conference: playoff_game nights 32-34, market day 26, news day 29.
    env, obs = _env_at("delhi_city_conference", 0, 10)
    hctx = HeuristicPolicy().context(obs, env)
    octx = _octx(OraclePolicy(), env)
    shock = range(32, 35)
    assert all(octx.demand(n) > hctx.demand(n) for n in shock)
    assert all(octx.occupancy(n) > hctx.occupancy(n) for n in shock)
    # True need follows true demand (housekeeping), maintenance is the heuristic's.
    assert octx.need_shifts("maintenance") == hctx.need_shifts("maintenance")
    assert len(octx.need_shifts("housekeeping")) == len(hctx.need_shifts("housekeeping"))


def test_room_night_cost_includes_the_marginal_labour() -> None:
    """The oracle's room-night cost is the variable cost plus the housekeeping and
    front-desk time an occupied room-night adds (labour standards x wages at straight time,
    departure share 1 / mean stay), so its prices maximise profit, not contribution before
    labour (it underpriced soft boutique nights and lost to the heuristic)."""
    env, _ = _env_at("goa_boutique_offseason", 0, 0)
    octx = _octx(OraclePolicy(), env)
    cfg = env.cfg
    p = cfg.params
    dep = 1 / guests.mean_los(cfg)
    hk = (dep * p.clean_min_departure + (1 - dep) * p.clean_min_stayover) / 60
    fd = dep * p.fd_min_per_arrival / 60
    want = p.variable_cost + hk * p.wage_hourly["housekeeping"] + fd * p.wage_hourly["front_desk"]
    assert octx.room_night_cost() == pytest.approx(want)
    assert octx.room_night_cost() > p.variable_cost + 5


def test_oracle_prices_higher_than_the_heuristic_before_a_shocks_market_day() -> None:
    # goa's wedding: prices stay under the GST threshold, so only the hidden shock separates them
    env, obs = _env_at("goa_boutique_offseason", 0, 10)
    hpol, opol = HeuristicPolicy(), OraclePolicy()
    hctx, octx = hpol.context(obs, env), _octx(opol, env)
    shock = range(30, 33)
    assert all(opol.target_bar(octx, n) > hpol.target_bar(hctx, n) for n in shock)


def test_oracle_holds_the_gst_threshold_on_a_sold_out_night() -> None:
    """On delhi's first summit night both types sell out at ₹7,500; one step
    above it the standard guest price jumps 12.4 % (5 % -> 18 % GST) and the hotel no longer
    fills, so the threshold is the best price whatever the oracle knows of the shock."""
    env, _ = _env_at("delhi_city_conference", 0, 10)
    pol = OraclePolicy()
    ctx = _octx(pol, env)
    n = 32
    threshold = float(env.cfg.params.gst_threshold)
    assert pol.target_bar(ctx, n) == threshold
    room = ctx.model(n).room
    at = pol.capped_margin(ctx, n, threshold, room)
    assert at > pol.capped_margin(ctx, n, threshold + 100, room)
    assert at > pol.capped_margin(ctx, n, threshold - 100, room)


def test_capped_margin_caps_each_room_type_at_its_share_of_the_free_rooms() -> None:
    """Each type keeps the margin of the bookings its share of the free rooms can seat; a capped
    type's overflow is not counted on the other type (counting the turn to
    the other type, as one night's choice set does, priced worse over the season in an A/B test,
    because per-night pricing does not see the long stays that cheaper full nights attract)."""
    env, _ = _env_at("nagpur_aging_property", 0, 0)
    pol = OraclePolicy()
    ctx = _octx(pol, env)
    n = 10
    bar = ctx.comp_rate(n)
    both = ctx.evaluate_by_type(n, bar)
    (d_std, m_std), (d_prem, m_prem) = both["standard"], both["premium"]
    share = ctx.rooms_in_service["premium"] / sum(ctx.rooms_in_service.values())
    room = (d_std + d_prem + d_prem / share) / 2  # total demand fits; premium does not
    want = m_std * min(1.0, room * (1 - share) / d_std) + m_prem * room * share / d_prem
    assert pol.capped_margin(ctx, n, bar, room) == pytest.approx(want)
    assert pol.capped_margin(ctx, n, bar, room) < m_std + m_prem
    assert pol.capped_margin(ctx, n, bar, 10 * room) == pytest.approx(m_std + m_prem)
    assert ctx.evaluate(n, bar) == pytest.approx((d_std + d_prem, m_std + m_prem))


def test_grid_best_maximises_the_capped_margin() -> None:
    env, _ = _env_at("nagpur_aging_property", 0, 0)
    pol = OraclePolicy()
    ctx = _octx(pol, env)
    for n in (3, 10, 20):
        room = ctx.model(n).room
        p, _, _ = pol.grid_best(ctx, n, room)
        grid = price_grid(ctx.comp_rate(n), ctx.facts["bar_bounds"], pol.gst_kinks(ctx))
        best = max(pol.capped_margin(ctx, n, x, room) for x in grid)
        assert pol.capped_margin(ctx, n, p, room) == pytest.approx(best)


def test_oracle_prices_soft_nights_near_market() -> None:
    env, obs = _env_at("goa_boutique_offseason", 0, 0)
    opol = OraclePolicy()
    octx = _octx(opol, env)
    ratios = [opol.target_bar(octx, n) / octx.comp_rate(n) for n in octx.nights(30)]
    assert 0.8 <= sum(ratios) / len(ratios) <= 1.15


# ---------------------------------------------------------------------------- groups


class _Worth(OraclePolicy):
    def __init__(self, worth: float) -> None:
        super().__init__()
        self.worth = worth

    def group_worth(self, ctx: DayContext, nights: dict[int, int], rate: float, ev: dict) -> float:
        return self.worth


def test_oracle_counters_at_the_hidden_max_rate() -> None:
    env, ev = _env_with_group()
    pol = _Worth(1.0)
    ctx = _octx(pol, env)
    hidden = env.oracle_view()["events"][ev["id"]]
    hidden["max_rate"] = float(ev["params"]["offered"]) * 1.2
    ctx.oracle["events"][ev["id"]] = hidden
    act = pol.on_group_request(ctx, ev)
    assert act == {
        "tool": "respond_to_event",
        "args": {
            "event_id": ev["id"],
            "option": "counter",
            "amount": math.floor(hidden["max_rate"] * 100) / 100,
        },
    }


def test_oracle_declines_a_group_that_does_not_pay_and_accepts_at_no_premium() -> None:
    env, ev = _env_with_group()
    ctx = _octx(_Worth(-1.0), env)
    assert _Worth(-1.0).on_group_request(ctx, ev)["args"]["option"] == "decline"  # type: ignore[index]
    pol = _Worth(1.0)
    ctx = _octx(pol, env)
    ctx.oracle["events"][ev["id"]]["max_rate"] = float(ev["params"]["offered"])
    assert pol.on_group_request(ctx, ev)["args"]["option"] == "accept"  # type: ignore[index]


class _NoDisplacement(OraclePolicy):
    def free_rooms(self, ctx: OracleDayContext, night: int) -> float:
        return 1e6


def test_oracle_group_worth_uses_the_hidden_pickup() -> None:
    env, ev = _env_with_group()
    pol = _NoDisplacement()
    ctx = _octx(pol, env)
    nights = {int(n): int(r) for n, r in ev["params"]["nights"].items()}
    rate = float(ev["params"]["offered"])
    ctx.oracle["events"][ev["id"]]["pickup"] = 1.0
    full = pol.group_worth(ctx, nights, rate, ev)
    ctx.oracle["events"][ev["id"]]["pickup"] = 0.7
    low = pol.group_worth(ctx, nights, rate, ev)
    # With nothing displaced, the 30 % shortfall loses the margin of the unpicked rooms and pays
    # 80 % of the rate on the 10 % beyond the allowance.
    g = ctx.facts["groups"]
    var = ctx.room_night_cost()  # variable cost + marginal labour
    anc = ev["params"]["ancillary"] * g["ancillary_margin"]
    lost = sum(
        (r - round(0.7 * r)) * (rate + anc - var)
        - g["attrition_damages"]
        * rate
        * max(0.0, r - round(0.7 * r) - g["attrition_allowance"] * r)
        for r in nights.values()
    )
    assert full - low == pytest.approx(lost)


def test_oracle_declines_when_the_true_displacement_outweighs_the_max_rate() -> None:
    # End to end (no stub): make the block's nights truly compressed, so the transient margin it
    # displaces exceeds even the hidden maximum rate's margin.
    env, ev = _env_with_group()
    pol = OraclePolicy()
    nights = {int(n): int(r) for n, r in ev["params"]["nights"].items()}
    calm = _octx(_NoDisplacement(), env)
    hidden = calm.oracle["events"][ev["id"]]
    max_rate = math.floor(float(hidden["max_rate"]) * 100) / 100
    assert _NoDisplacement().group_worth(calm, nights, max_rate, ev) > 0
    ctx = _octx(pol, env)
    for n in range(ctx.day, ctx.horizon):  # x10: goa's monsoon demand needs it to compress
        ctx.oracle["nights"][str(n)]["event_index"] *= 10.0
    assert ctx.model(min(nights)).room > 0
    assert pol.group_worth(ctx, nights, max_rate, ev) < 0
    assert pol.on_group_request(ctx, ev) == {
        "tool": "respond_to_event",
        "args": {"event_id": ev["id"], "option": "decline"},
    }


# ---------------------------------------------------------------------------- complaints


def _complaint(ctx: OracleDayContext, severity: str, value: float) -> dict:
    """A complaint whose stay scored exactly the reference score (its own record is neutral)."""
    q0 = ctx.facts["terminal"]["reference_score"]
    ctx.oracle["events"]["C1"] = {"severity": severity, "stay_weight": 1.0, "stay_score": q0}
    return {
        "id": "C1",
        "type": "complaint",
        "text": "Guest complaint. The worst stay ever.",
        "params": {"booking_id": 1, "stay_value": value},
    }


def _resp(option: str, amount: float | None = None) -> dict:
    args: dict = {"event_id": "C1", "option": option}
    if amount is not None:
        args["amount"] = amount
    return {"tool": "respond_to_event", "args": args}


def test_oracle_complaints_on_the_hidden_severity() -> None:
    env, _ = _env_at("goa_boutique_offseason", 0, 0)
    pol = OraclePolicy()
    ctx = _octx(pol, env)
    cfg = env.sim.cfg
    # Mild: an apology resolves it whatever the tone says.
    assert pol.on_complaint(ctx, _complaint(ctx, "mild", 15000.0)) == _resp("apologize")
    # Moderate: refund exactly the threshold (cheaper than the unresolved cost at goa's V).
    thr = events.refund_threshold(cfg, "moderate")
    assert thr == 0.40 * cfg.comp_base
    assert pol.on_complaint(ctx, _complaint(ctx, "moderate", 15000.0)) == _resp("refund", thr)
    # A threshold above the stay value cannot be met: ignore.
    assert events.refund_threshold(cfg, "severe") > 1000.0
    assert pol.on_complaint(ctx, _complaint(ctx, "severe", 1000.0)) == _resp("ignore")


def test_oracle_ignores_a_complaint_whose_refund_costs_more_than_the_guest_flow() -> None:
    env, _ = _env_at("goa_boutique_offseason", 0, 0)
    pol = OraclePolicy()
    ctx = _octx(pol, env)
    t = ctx.facts["terminal"]
    cost = t["complaint_weight"] * (t["reference_score"] - t["complaint_score"])
    cost *= t["guest_star_value"]
    thr = events.refund_threshold(env.sim.cfg, "severe")
    t["guest_star_value"] *= 0.99 * thr / cost  # unresolved now costs just under the refund
    assert pol.on_complaint(ctx, _complaint(ctx, "severe", 50000.0)) == _resp("ignore")
    t["guest_star_value"] *= 1.02 / 0.99  # and now just over it
    assert pol.on_complaint(ctx, _complaint(ctx, "severe", 50000.0)) == _resp("refund", thr)


# ---------------------------------------------------------------------------- overbooking


def test_oracle_overbooks_only_nights_truly_sold_out_within_the_cap() -> None:
    env, _ = _env_at("delhi_city_conference", 0, 5)
    pol = OraclePolicy()
    ctx = _octx(pol, env)
    cap = int(ctx.facts["overbook_cap_rooms"])
    for n in ctx.nights(30):
        k = pol.overbook_target(ctx, n)
        assert 0 <= k <= cap
        if ctx.occupancy(n) < 1.0:
            assert k == 0
    assert any(pol.overbook_target(ctx, n) > 0 for n in range(20, 24))  # the citywide


# ---------------------------------------------------------------------------- marketing


def test_oracle_marketing_survives_a_zero_maximum_lift() -> None:
    cfg = load_scenario("goa_boutique_offseason")
    cfg = cfg.model_copy(update={"params": cfg.params.model_copy(update={"mkt_max_lift": 0.0})})
    env = HotelEnv(cfg)
    obs, _ = env.reset(0)
    pol = OraclePolicy()
    assert pol.marketing_target(_octx(pol, env)) == 0.0
    done = False
    while not done:
        obs, _, done, _, info = env.step(pol.act(obs, env))
        assert not info["invalid_action"], obs.text


def test_oracle_stops_marketing_when_the_lag_outlasts_the_season() -> None:
    env, _ = _env_at("goa_boutique_offseason", 0, 0)
    horizon = env.sim.horizon
    env, _ = _env_at("goa_boutique_offseason", 0, horizon - 2)
    pol = OraclePolicy()
    assert pol.marketing_target(_octx(pol, env)) == 0.0


# ---------------------------------------------------------------------------- whole seasons


@pytest.mark.parametrize("scenario", PUBLIC)
def test_every_oracle_action_is_valid_over_a_season(scenario: str) -> None:
    env = HotelEnv(scenario)
    obs, _ = env.reset(0)
    pol = OraclePolicy()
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
    assert {"set_prices", "end_day"} <= tools


def test_oracle_is_deterministic() -> None:
    pol = OraclePolicy()
    assert (
        run_policy(pol, "goa_boutique_offseason", 0).raw
        == run_policy(pol, "goa_boutique_offseason", 0).raw
    )


def test_complaint_value_includes_the_replaced_stay() -> None:
    """Leaving a complaint unresolved replaces the stay's own record (weight w_s, score s_s) with
    the complaint override, so it costs (w_c (q0 - s_c) + w_s (s_s - q0)) x V."""
    env, _ = _env_at("goa_boutique_offseason", 0, 0)
    pol = OraclePolicy()
    ctx = _octx(pol, env)
    t = ctx.facts["terminal"]
    q0, override = (
        t["reference_score"],
        t["complaint_weight"] * (t["reference_score"] - t["complaint_score"]),
    )
    thr = events.refund_threshold(env.sim.cfg, "severe")
    ev = _complaint(ctx, "severe", 50000.0)
    # The override alone costs just under the refund; replacing a good stay tips it over.
    t["guest_star_value"] = 0.99 * thr / override
    ctx.oracle["events"]["C1"].update(stay_weight=1.0, stay_score=q0 + 0.5)
    assert pol.on_complaint(ctx, ev) == _resp("refund", thr)
    # The override alone costs just over the refund; replacing a bad stay brings it under.
    t["guest_star_value"] = 1.01 * thr / override
    ctx.oracle["events"]["C1"].update(stay_score=q0 - 0.5)
    assert pol.on_complaint(ctx, ev) == _resp("ignore")


def test_oracle_view_gives_an_open_complaints_stay_record() -> None:
    env = HotelEnv("goa_boutique_offseason")
    env.reset(0)
    while not any(ev.type == "complaint" for ev in env.sim.awaiting()):
        env.step({"tool": "end_day", "args": {}})
    ev = next(ev for ev in env.sim.awaiting() if ev.type == "complaint")
    rec = next(
        r
        for r in env.sim.state.stays
        if r.booking_id == ev.params["booking_id"] and r.reason == "stay"
    )
    hidden = env.oracle_view()["events"][ev.id]
    assert hidden["stay_weight"] == rec.weight and hidden["stay_score"] == rec.score
