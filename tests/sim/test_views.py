"""The read-only views."""

from __future__ import annotations

import copy
import datetime
import json
from typing import Any

import pytest

from hotel_rl_env.config import DEPARTMENTS, SEGMENTS, list_scenarios, load_scenario
from hotel_rl_env.sim import demand, guests, market
from hotel_rl_env.sim.checks import DecisionError
from hotel_rl_env.sim.engine import Simulation


def _sim(
    name: str = "delhi_city_conference", seed: int = 0, with_history: bool = False
) -> Simulation:
    return Simulation(load_scenario(name), seed, with_history=with_history)


def _advance(sim: Simulation, days: int) -> Simulation:
    for _ in range(days):
        sim.end_day()
    return sim


def _all_views(sim: Simulation) -> list[dict[str, Any]]:
    d = sim.state.day
    return [
        sim.view_forecast(d, d + 30),
        sim.view_performance(14),
        sim.view_operations(),
        sim.view_inbox(),
        sim.view_briefing(),
        sim.view_hotel_facts(),
        sim.view_settings(),
        sim.view_conversion(0, sim.horizon - 1, -90, d),
        sim.oracle_view(),
    ]


@pytest.fixture(scope="module")
def mid() -> Simulation:
    """delhi_city_conference on day 12, with history."""
    return _advance(_sim(with_history=True), 12)


def test_views_are_deep_copies():
    sim = _sim()
    v = sim.view_settings()
    v["bar"][0] = -1
    v["headcount"]["housekeeping"]["pending_start_days"].append(99)
    assert sim.view_settings()["bar"][0] != -1
    assert sim.state.departments["housekeeping"].pending == []
    f = sim.view_forecast(0, 3)
    f["nights"][0]["on_books"]["leisure"] = -5
    assert sim.view_forecast(0, 3)["nights"][0]["on_books"]["leisure"] >= 0


def test_views_are_pure_and_json_round_trip(mid):
    before = copy.deepcopy(mid.state)
    for v in _all_views(mid):
        assert json.loads(json.dumps(v)) == v
    assert mid.state == before


def test_day0_views_and_after_the_season():
    sim = _sim("goa_boutique_offseason")
    for v in _all_views(sim):
        assert json.loads(json.dumps(v)) == v
    assert sim.view_briefing()["yesterday"] is None
    _advance(sim, sim.horizon)
    b = sim.view_briefing()
    assert b["days_remaining"] == 0 and b["yesterday"]["night"] == sim.horizon - 1
    assert sim.view_performance(3)["nights"][-1]["night"] == sim.horizon - 1


# ---------------------------------------------------------------- get_forecast

FORECAST_COLUMNS = {
    "night",
    "weekday",
    "bar",
    "premium",
    "comp_rate",
    "comps_sold_out",
    "on_books",
    "on_books_total",
    "group_block_rooms",
    "pickup_1d",
    "pickup_7d",
    "last_year",
    "forecast_demand",
    "forecast_to_come",
    "forecast_occupancy",
    "overbook_limit",
}


def test_forecast_columns(mid):
    v = mid.view_forecast(mid.state.day, mid.state.day + 60)
    assert v["forecast_error_pct"] == 15
    rows = v["nights"]
    assert rows[0]["night"] == 12 and rows[-1]["night"] == mid.horizon - 1  # clipped
    for r in rows:
        assert set(r) == FORECAST_COLUMNS
        assert set(r["on_books"]) == {"leisure", "corporate", "group"}
        assert r["last_year"] is not None and set(r["last_year"]) == {"occupancy", "adr"}
        assert r["premium"] - r["bar"] == mid.cfg.premium_differential
        assert r["comps_sold_out"] == market.comps_sold_out(mid.cfg, r["night"], 12)
    # convention night 20-23: comps sell out
    assert any(r["comps_sold_out"] > 0 for r in rows if 20 <= r["night"] <= 23)


def test_forecast_on_books_matches_the_index(mid):
    st = mid.state
    for r in mid.view_forecast(12, 30)["nights"]:
        n = r["night"]
        assert r["on_books_total"] == st.books.get((n, "standard"), 0) + st.books.get(
            (n, "premium"), 0
        )


def test_forecast_rejects_bad_ranges(mid):
    with pytest.raises(DecisionError):
        mid.view_forecast(10, 5)
    with pytest.raises(DecisionError):
        mid.view_forecast(0, 5)  # wholly in the past
    with pytest.raises(DecisionError):
        mid.view_forecast(0, "x")


def test_forecast_is_independent_of_price_and_marketing():
    a, b = _sim(), _sim()
    b.set_prices([{"from_night": 0, "to_night": 44, "bar": b.state.bar[0] * 1.3}])
    b.set_marketing_budget(1000)
    fa, fb = a.view_forecast(0, 44)["nights"], b.view_forecast(0, 44)["nights"]
    assert [r["forecast_demand"] for r in fa] == [r["forecast_demand"] for r in fb]


@pytest.mark.parametrize("name", list_scenarios())
def test_forecast_is_unbiased_at_the_starting_budget(name: str) -> None:
    """On day 0, under unchanged marketing, the forecast's to-come demand matches the expected
    bookings still to come (shoppers from `shopper_mean` at the day's real marketing lift x the
    inside share x the stay survival) within 3 %, pooled over nights 0-29 (before any shock,
    which the hotel cannot know on day 0) and 10 seeds; the forecast error is mean one."""
    cfg = load_scenario(name)
    nights = range(30)
    assert all(n > nights[-1] for sh in cfg.shocks for n in range(sh.nights[0], sh.nights[1] + 1))
    inside = 1 - cfg.params.outside_share_at_market
    fc_sum = truth_sum = 0.0
    for seed in range(10):
        sim = Simulation(cfg, seed, with_history=False)
        mult = sim.oracle_view()["marketing"]["mult_today"]
        arrivals = {
            (a, s): inside * sum(demand.shopper_mean(cfg, s, a, d, mult) for d in range(a + 1))
            for a in nights
            for s in SEGMENTS
        }
        for n in nights:
            for s in SEGMENTS:
                q = 1 - 1 / cfg.segment(s).los_mean
                truth_sum += sum(arrivals[a, s] * q ** (n - a) for a in range(n + 1))
        fc_sum += sum(r["forecast_to_come"] for r in sim.view_forecast(0, nights[-1])["nights"])
    assert fc_sum / truth_sum == pytest.approx(1.0, abs=0.03)


def test_forecast_formula_for_one_night():
    """X11: to come = sum over arrival nights a <= n, segments of F(a) x lead mass x inside share
    x P(LOS >= n - a + 1); demand = held + to come."""
    sim = _advance(_sim(), 3)
    cfg, t, n = sim.cfg, 3, 9
    inside = 1 - cfg.params.outside_share_at_market
    want = 0.0
    lift = demand.start_lift(cfg)
    for a in range(t, n + 1):
        known = market.known_event_index(cfg, a, t, "hotel")
        err = market.forecast_error(cfg, sim.seed, a, t)
        for s in SEGMENTS:
            seg = cfg.segment(s)
            f = cfg.base_shoppers[s] * known * seg.dow[cfg.weekday(a)] * err
            f *= lift if s == "leisure" else 1.0  # the starting budget's steady-state lift
            mass = sum(demand.lead_pmf(seg)[: a - t + 1])
            want += f * mass * inside * (1 - 1 / seg.los_mean) ** (n - a)
    row = sim.view_forecast(n, n)["nights"][0]
    assert row["forecast_to_come"] == pytest.approx(want, abs=0.05)
    held = row["on_books_total"] + row["group_block_rooms"]
    assert row["forecast_demand"] == pytest.approx(held + want, abs=0.1)


def test_pickup_is_the_change_in_on_books():
    sim = _advance(_sim(), 8)
    before = {r["night"]: r["on_books_total"] for r in sim.view_forecast(8, 40)["nights"]}
    sim.end_day()
    for r in sim.view_forecast(9, 40)["nights"]:
        assert r["pickup_1d"] == r["on_books_total"] - before[r["night"]]
    sim2 = _advance(_sim(), 2)
    snap = {r["night"]: r["on_books_total"] for r in sim2.view_forecast(2, 44)["nights"]}
    _advance(sim2, 7)
    for r in sim2.view_forecast(9, 44)["nights"]:
        assert r["pickup_7d"] == r["on_books_total"] - snap[r["night"]]


# ---------------------------------------------------------------- get_performance


def test_performance_rows(mid):
    v = mid.view_performance(10)
    rows = v["nights"]
    assert [r["night"] for r in rows] == list(range(2, 12))
    for r in rows:
        assert (r["comp"] is None) == (r["night"] > 12 - 7)
        assert set(r["conversion"]) == set(SEGMENTS)
        conv = mid.view_conversion(0, mid.horizon - 1, r["night"], r["night"])
        assert r["conversion"] == conv
        assert r["profit"] == pytest.approx(r["revenue"] - r["costs"], abs=0.02)
    old = rows[0]["comp"]
    assert old is not None and set(old) == {"comp_occupancy", "comp_adr", "mpi", "ari", "rgi"}
    ls = v["last_season"]
    assert set(ls) >= {"nights", "pickup_curve", "cancellations", "late_wash", "group_wash"}
    assert v["season_to_date"]["profit"] == pytest.approx(mid.total_profit, abs=0.05)
    with pytest.raises(DecisionError):
        mid.view_performance(0)


def test_performance_without_history_has_no_last_season():
    sim = _advance(_sim("goa_boutique_offseason"), 2)
    assert sim.view_performance(5)["last_season"] is None
    assert sim.view_forecast(2, 3)["nights"][0]["last_year"] is None


# ---------------------------------------------------------------- get_operations


def test_operations(mid):
    v = mid.view_operations()
    assert set(v["departments"]) == set(DEPARTMENTS)
    for k, d in v["departments"].items():
        st = mid.state.departments[k]
        assert (d["approved"], d["filled"], d["pending_start_days"]) == (
            st.approved,
            st.filled,
            sorted(st.pending),
        )
        assert list(d["need_shifts_by_night"]) == [str(n) for n in range(12, 33)]
        assert d["need_peak_fte"] >= d["need_mean_fte"] > 0
    assert v["departments"]["maintenance"]["pm_shifts_to_stay_current"] > 0
    rooms = v["rooms"]
    assert rooms["open_work_orders"] == len(rooms["out_of_order"])
    assert rooms["pm_overdue_at_start"] == mid.state.counters["pm_overdue_start"]


def test_maintenance_need_uses_last_season_until_a_week_has_closed():
    """With no closed nights the recent repair mean is empty; the need falls back on last
    season's mean repair work (public history) until `MAINT_NEED_MIN_NIGHTS` nights close."""
    from hotel_rl_env.sim import views

    sim = _sim(with_history=True)
    ls = sim.view_performance(1)["last_season"]
    repair = ls["maintenance"]["repair_shifts_per_day"]
    assert repair > 0
    need = sim.view_operations()["departments"]["maintenance"]["need_shifts_by_night"]
    assert set(need.values()) == {round(repair, 2)}
    _advance(sim, views.MAINT_NEED_MIN_NIGHTS)
    recent = [ns.work["maintenance"] for ns in sim.state.night_stats]
    need = sim.view_operations()["departments"]["maintenance"]["need_shifts_by_night"]
    assert set(need.values()) == {round(sum(recent) / len(recent), 2)}


def test_operations_lists_major_repairs_with_their_return():
    sim = _sim("nagpur_aging_property")
    ooo = sim.view_operations()["rooms"]["out_of_order"]
    major = [r for r in ooo if r["tier"] == "major"]
    assert len(major) == sim.cfg.start_major_repairs
    p = sim.cfg.params
    assert all(
        r["expected_return_day"] == -(-p.repair_tiers["major"].hours // p.repair_hours_per_day)
        for r in major
    )
    assert sim.view_operations()["rooms"]["pm_overdue"] == sim.state.counters["pm_overdue_start"]


# ---------------------------------------------------------------- inbox and briefing


def test_inbox_lists_answerable_items_with_examples_and_news_as_info():
    sim = _sim()
    news_day = sim.cfg.shocks[0].news_day
    assert news_day is not None
    _advance(sim, news_day)
    v = sim.view_inbox()
    assert all(e["type"] != "market_news" for e in v["open"])
    assert [i["type"] for i in v["info"]] == ["market_news"]
    for e in v["open"]:
        assert e["example"]["tool"] == "respond_to_event"
        assert e["example"]["args"]["option"] in e["options"]
        assert e["answer_by_day"] >= sim.state.day
        assert "max_rate" not in json.dumps(e) and "severity" not in json.dumps(e)
    b = sim.view_briefing()
    assert b["inbox"]["news"] and b["inbox"]["open"] == len(v["open"])


def test_briefing_flash_report(mid):
    b = mid.view_briefing()
    y = b["yesterday"]
    assert y["night"] == 11
    for key in ("occupancy", "adr", "revpar", "last_year", "comp_rate", "lines", "profit"):
        assert key in y
    assert set(y["staffing"]) == set(DEPARTMENTS)
    assert {"cancellations", "no_shows", "walks", "new_out_of_order", "survey"} <= set(y)
    assert set(b["today"]) == {"arrivals", "departures", "stayovers"}
    assert b["pace"]["next_7"]["nights"] == 7 and b["pace"]["next_30"]["nights"] == 30
    assert b["pace"]["next_7"]["last_year_same_lead"] is not None
    assert {"new", "due_today", "due_tomorrow", "open"} <= set(b["inbox"])


def test_briefing_today_matches_tonights_seating():
    sim = _advance(_sim(), 5)
    today = sim.view_briefing()["today"]
    sim.end_day()
    ns = sim.state.night_stats[-1]
    # stayovers are certain; arrivals shrink by no-shows and walks
    assert ns.stayovers <= today["stayovers"] + today["arrivals"]
    assert ns.departures == today["departures"]


# ---------------------------------------------------------------- facts, settings, conversion


def test_hotel_facts():
    sim = _sim()
    f = sim.view_hotel_facts()
    p = sim.cfg.params
    assert f["terminal"]["guest_star_value"] == round(guests.guest_star_value(sim.cfg), 2)
    assert f["terminal"]["pm_visit_cost"] == round(p.pm_hours * p.wage_hourly["maintenance"], 2)
    assert f["pay_rules"]["paid_floor"] == 1.0 and f["pay_rules"]["premium_rate"] == 1.5
    # monthly CTC per FTE, and the hourly wage the sim derives from it (CTC / (26 x 8))
    assert f["pay_rules"]["salary_monthly"] == p.salary_monthly
    for d, ctc in p.salary_monthly.items():
        assert f["pay_rules"]["wage_hourly"][d] == round(ctc / 208, 2)
    assert f["labour_standards"]["clean_minutes_departure"] == 35
    assert f["overbook_cap_rooms"] == 12
    assert f["bar_bounds"][0] < sim.state.bar[0] < f["bar_bounds"][1]


def test_settings_reflect_decisions():
    sim = _sim()
    sim.set_prices([{"from_night": 3, "to_night": 4, "bar": 6500}])
    sim.set_overbooking([{"from_night": 3, "to_night": 3, "rooms": 4}])
    sim.set_headcount("front_desk", 6)
    v = sim.view_settings()
    assert v["bar"][3:5] == [6500, 6500] and v["premium"][3] == 6500 + sim.cfg.premium_differential
    assert v["overbook"][3] == 4 and v["overbook"][4] == 0
    assert v["headcount"]["front_desk"]["approved"] == 6
    assert v["headcount"]["front_desk"]["pending_start_days"] == [sim.cfg.params.hire_lead_days] * (
        6 - sim.state.departments["front_desk"].filled
    )
    (blk,) = v["group_blocks"]
    assert blk["contracted"] and blk["picked_up"] is None and "pickup" not in blk


def test_conversion_sums_requests():
    sim = _advance(_sim(), 4)
    v = sim.view_conversion(5, 10, 0, 3)
    for s in SEGMENTS:
        sh = sum(
            x[0]
            for (n, d, seg), x in sim.state.requests.items()
            if seg == s and 5 <= n <= 10 and 0 <= d <= 3
        )
        assert v[s]["shoppers"] == sh
        assert v[s]["bookings"] <= sh
    with pytest.raises(DecisionError):
        sim.view_conversion(5, 4, 0, 3)


# ---------------------------------------------------------------- oracle


def test_oracle_view():
    sim = _advance(_sim(), 3)
    o = sim.oracle_view()
    assert list(o["nights"]) == [str(n) for n in range(3, sim.horizon)]
    assert o["shocks"][0]["name"] == "summit_delegations"
    for s in SEGMENTS:
        seg = o["segments"][s]
        assert seg["beta"] == pytest.approx(seg["elasticity"] / 0.5)
        assert seg["p_early_cancel"] + seg["p_late_cancel"] == pytest.approx(seg["cancel_overall"])
    assert o["marketing"]["mult_today"] > 1
    open_ids = {e["id"] for e in sim.view_inbox()["open"]}
    assert set(o["events"]) == open_ids
    # the shock is in the true index before anyone knows of it
    n = sim.cfg.shocks[0].nights[0]
    assert o["nights"][str(n)]["event_index"] == pytest.approx(market.event_index(sim.cfg, n))
    assert market.known_event_index(sim.cfg, n, 3, "hotel") < market.event_index(sim.cfg, n)


def test_dates_follow_the_scenario_start_date():
    sim = _sim("delhi_city_conference")
    undated = Simulation(sim.cfg.model_copy(update={"start_date": None}), 0)
    assert undated.date_of(0) is None
    dated = Simulation(sim.cfg.model_copy(update={"start_date": datetime.date(2026, 10, 26)}), 0)
    assert dated.date_of(11) == "6 Nov 2026"
    assert dated.view_briefing()["date"] == "26 Oct 2026"
    assert dated.view_hotel_facts()["start_date"] == "26 Oct 2026"
