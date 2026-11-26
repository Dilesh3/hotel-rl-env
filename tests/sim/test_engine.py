"""The engine: warm-up, decisions, the end_day order, the season's end."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from hotel_rl_env.config import DEPARTMENTS, list_scenarios, load_scenario
from hotel_rl_env.sim import guests, history
from hotel_rl_env.sim.checks import DecisionError, overbook_cap, price_bounds
from hotel_rl_env.sim.engine import DayResult, Simulation
from hotel_rl_env.sim.state import COST_LINES, REVENUE_LINES, Event


def _sim(name: str = "goa_boutique_offseason", seed: int = 0, **kw: Any) -> Simulation:
    return Simulation(load_scenario(name), seed, with_history=kw.pop("with_history", False), **kw)


def _run(sim: Simulation) -> list[DayResult]:
    out = []
    while not sim.done:
        out.append(sim.end_day())
    return out


# ---------------------------------------------------------------- warm-up and day 0


def test_warmup_books_rooms_and_posts_nothing():
    sim = _sim("delhi_city_conference")
    st = sim.state
    assert st.day == 0
    assert all(not led.lines for led in st.ledger)
    assert st.bar == [float(x) for x in st.bar]
    on_books = [st.books.get((n, "standard"), 0) + st.books.get((n, "premium"), 0) for n in (0, 1)]
    assert min(on_books) > 0
    assert any(day < 0 for (_n, day, _s) in st.requests)
    assert all(b.booked_day < 0 for b in st.bookings if b.segment != "group")
    assert st.adstock == []


def test_contracted_groups_placed_as_blocks_before_warmup():
    sim = _sim("delhi_city_conference")
    (block,) = sim.state.groups
    cutoff = 19 - sim.cfg.params.group_cutoff_days  # the block's first night is 19
    assert block.contracted and block.picked is None and block.cutoff_day == cutoff
    # cut on its cut-off day: picked rooms become group bookings at the block rate
    while sim.state.day <= cutoff:
        sim.end_day()
    assert block.picked is not None
    gb = [b for b in sim.state.bookings if b.group_id == block.id]
    assert gb and all(b.segment == "group" and b.rates[0] == block.rate for b in gb)
    assert sum(b.nights for b in gb) == sum(block.picked.values())


def test_rooms_terminal_is_zero_at_the_start():
    for name in list_scenarios():
        assert _sim(name).rooms_terminal() == 0.0


# ---------------------------------------------------------------- the season


@pytest.mark.parametrize("name", list_scenarios())
def test_season_is_deterministic_and_seed_dependent(name):
    a, b, c = _sim(name), _sim(name), _sim(name, seed=1)
    ra, rb, rc = _run(a), _run(b), _run(c)
    assert ra == rb
    assert ra != rc
    assert ra[-1].done and ra[-1].terminal_value == a.terminal_value
    assert all(not r.done and r.terminal_value == 0.0 for r in ra[:-1])
    assert len(ra) == a.horizon
    with pytest.raises(DecisionError):
        a.end_day()


def test_every_day_has_a_ledger_and_profit_is_its_profit():
    sim = _sim()
    res = _run(sim)
    assert [led.day for led in sim.state.ledger] == list(range(sim.horizon))
    assert [r.profit for r in res] == [led.profit for led in sim.state.ledger]
    assert len(sim.state.night_stats) == sim.horizon


def _inject_open_items(sim: Simulation) -> tuple[Event, Event]:
    """An open group request and an open complaint on the last day (none can arise naturally in
    the last days: group nights start 7+ days out)."""
    st = sim.state
    h = sim.horizon
    grp = Event(
        id="EG",
        type="group_request",
        created_day=st.day,
        deadline_day=st.day + 3,
        text="injected group",
        options=["accept", "decline", "counter"],
        default_option="decline",
        params={
            "nights": {h - 2: 4, h - 1: 4},
            "block_id": "GX",
            "offered": 100.0,
            "ancillary": 0.0,
            "cutoff_day": h - 16,
        },
        hidden={"max_rate": 110.0, "pickup": 0.8},
    )
    rec = next(r for r in st.stays if r.reason == "stay")
    cmp = Event(
        id="EC",
        type="complaint",
        created_day=st.day,
        deadline_day=st.day + 2,
        text="injected complaint",
        options=["apologize", "refund", "ignore"],
        default_option="ignore",
        params={"booking_id": rec.booking_id, "stay_value": 300.0},
        hidden={"severity": "moderate"},
    )
    st.events += [grp, cmp]
    return grp, cmp


def test_rewards_sum_to_raw_with_open_items_at_end():
    """Review Focus 3: guests in house, an open group request, an open complaint and a pending
    hire starting after the season at the end. Rewards equal an independent recomputation."""
    sim = _sim("delhi_city_conference")
    h = sim.horizon
    profits = []
    while sim.state.day < h - 1:
        if sim.state.day == h - 5:
            hk = sim.state.departments["housekeeping"]
            out = sim.set_headcount("housekeeping", hk.filled + len(hk.pending) + 2)
            assert out["recruiting"] == 0.0 and min(out["pending"]) >= h
        profits.append(sim.end_day().profit)
    grp, cmp = _inject_open_items(sim)
    in_house = [b.id for b in sim.state.bookings if b.status == "in_house"]
    assert in_house
    last = sim.end_day()
    profits.append(last.profit)
    st, cfg, p = sim.state, sim.cfg, sim.cfg.params

    assert last.done and grp.status == "expired" and cmp.status == "expired"
    assert [r.reason for r in st.stays if r.booking_id == cmp.params["booking_id"]].count(
        "complaint"
    ) == 1
    owed = {r.booking_id for r in st.stays if r.reason == "stay" and r.day == h - 1}
    assert set(in_house) <= owed | {b.id for b in st.bookings if not b.conditions}
    assert all(led.lines.get("recruiting", 0.0) == 0.0 for led in st.ledger if led.day >= h - 5)

    cash = sum(
        sum(led.lines.get(k, 0.0) for k in REVENUE_LINES)
        - sum(led.lines.get(k, 0.0) for k in COST_LINES)
        for led in st.ledger
    )
    overdue_end = sum(1 for r in st.rooms if h - r.last_pm_day > p.pm_overdue_days)
    rooms = (
        -(overdue_end - st.counters["pm_overdue_start"]) * p.pm_hours * p.wage_hourly["maintenance"]
    )
    expected = cash + guests.guest_terminal(cfg, st.stays) + rooms
    assert sum(profits) + last.terminal_value == pytest.approx(expected, rel=1e-12, abs=1e-6)


def _script(sim: Simulation, look: bool) -> None:
    """A fixed action script; with `look`, every view (and last_season) is read each day."""
    d = sim.state.day
    if look:
        sim.view_forecast(d, d + 30)
        sim.view_performance(7)
        sim.view_operations()
        sim.view_inbox()
        sim.view_briefing()
        sim.view_hotel_facts()
        sim.view_settings()
        sim.view_conversion(0, sim.horizon - 1, -90, d)
        sim.oracle_view()
        history.last_season(sim.cfg, sim.seed)
    if d == 0:
        sim.set_prices([{"from_night": 0, "to_night": 10, "bar": sim.state.bar[0] * 0.95}])
        sim.set_marketing_budget(150)
        sim.set_overbooking([{"from_night": 5, "to_night": 20, "rooms": 2}])
    if d == 3:
        sim.set_headcount("housekeeping", 3)
    for ev in list(sim.state.events):
        if ev.status == "open" and ev.options:
            opt = "refund" if ev.type == "complaint" else "decline"
            sim.respond_to_event(ev.id, opt, 80.0 if opt == "refund" else None)


def _fingerprint(sim: Simulation) -> tuple:
    st = sim.state
    return (
        [led.lines for led in st.ledger],
        [(b.id, b.status, b.origin) for b in st.bookings],
        [(r.booking_id, r.reason, r.score) for r in st.stays],
        st.survey,
        [(e.id, e.status) for e in st.events],
        sim.terminal_value,
    )


def test_lookups_and_history_do_not_change_trajectory():
    """Review Focus 5."""
    a = _sim(with_history=True)
    b = _sim(with_history=True)
    ra, rb = [], []
    while not a.done:
        _script(a, look=False)
        ra.append(a.end_day())
        _script(b, look=True)
        rb.append(b.end_day())
    assert ra == rb
    assert _fingerprint(a) == _fingerprint(b)


# ---------------------------------------------------------------- decisions


def _bad_calls(sim: Simulation) -> list[tuple[str, tuple, dict]]:
    h = sim.horizon
    lo, hi = price_bounds(sim.cfg)
    ok = {"from_night": 1, "to_night": 5, "bar": lo + 1}
    return [
        ("set_prices", ([{"from_night": 3, "to_night": 1, "bar": 6000}],), {}),
        ("set_prices", ([{"from_night": 0, "to_night": h, "bar": 6000}],), {}),
        ("set_prices", ([{"from_night": 0, "to_night": 2, "bar": -5}],), {}),
        ("set_prices", ([{"from_night": 0, "to_night": 2, "bar": hi + 1}],), {}),
        ("set_prices", ([ok, {"from_night": 4, "to_night": 6, "bar": lo + 2}],), {}),
        ("set_prices", ([ok, {"from_night": 0, "to_night": 2}],), {}),
        ("set_prices", ([{"from_night": 6, "to_night": 7}],), {}),  # missing bar
        ("set_prices", (["3-5 at 120"],), {}),  # an entry that is not an object
        ("set_prices", ([{"to_night": 7, "bar": 6000}],), {}),  # missing from_night
        ("set_prices", ({"from_night": 6},), {}),  # changes not a list
        ("set_overbooking", ([{"from_night": 6, "to_night": 7}],), {}),  # missing rooms
        ("set_prices", ([{"from_night": True, "to_night": 2, "bar": 5000}],), {}),
        ("set_prices", ([],), {}),
        ("set_overbooking", ([{"from_night": 0, "to_night": 2, "rooms": -1}],), {}),
        (
            "set_overbooking",
            ([{"from_night": 0, "to_night": 2, "rooms": overbook_cap(sim.cfg) + 1}],),
            {},
        ),
        ("set_overbooking", ([{"from_night": 0, "to_night": 2, "rooms": 1.5}],), {}),
        ("set_headcount", ("chefs", 3), {}),
        ("set_headcount", ("housekeeping", -1), {}),
        ("set_headcount", ("housekeeping", 2.5), {}),
        ("set_headcount", ("housekeeping", sim.cfg.total_rooms + 1), {}),
        ("set_marketing_budget", (-1,), {}),
        ("set_marketing_budget", (1e9,), {}),
        ("respond_to_event", ("nope", "accept"), {}),
    ]


def test_invalid_batch_no_side_effect():
    sim = _sim()
    sim.end_day()  # so night 0 is in the past
    calls = [
        *_bad_calls(sim),
        ("set_prices", ([{"from_night": 0, "to_night": 2, "bar": 6000}],), {}),  # past night
    ]
    for name, args, kw in calls:
        before = copy.deepcopy(sim.state)
        with pytest.raises(DecisionError):
            getattr(sim, name)(*args, **kw)
        assert sim.state == before, name


def test_batch_errors_name_each_entry():
    sim = _sim()
    lo = price_bounds(sim.cfg)[0]
    with pytest.raises(DecisionError) as e:
        sim.set_prices(
            [
                {"from_night": 1, "to_night": 5, "bar": lo + 1},
                {"from_night": 3, "to_night": 1, "bar": lo + 1},
                {"from_night": 2, "to_night": 3, "bar": -5},
            ]
        )
    assert len(e.value.errors) == 2
    assert e.value.errors[0].startswith("change 1") and e.value.errors[1].startswith("change 2")
    with pytest.raises(DecisionError) as e:
        sim.set_prices(
            [
                {"from_night": 1, "to_night": 5, "bar": lo + 1},
                {"from_night": 5, "to_night": 6, "bar": lo + 1},
            ]
        )
    assert e.value.errors == ["change 1: nights 5-6 overlap change 0 (1-5)"]


def test_decisions_apply_and_echo():
    sim = _sim()
    lo = price_bounds(sim.cfg)[0]
    out = sim.set_prices([{"from_night": 2, "to_night": 4, "bar": lo + 10}])
    assert sim.state.bar[2:5] == [lo + 10] * 3
    assert out["changes"][0]["premium"] == lo + 10 + sim.cfg.premium_differential
    sim.set_overbooking([{"from_night": 0, "to_night": 1, "rooms": 2}])
    assert sim.state.overbook[:3] == [2, 2, 0]
    assert sim.set_marketing_budget(99.5) == {"daily_amount": 99.5}
    out = sim.set_headcount("maintenance", 0)
    assert out["approved"] == 0 and out["filled"] == 0 and out["severance"] > 0


def test_market_news_needs_no_answer():
    sim = _sim("delhi_city_conference")
    news_day = sim.cfg.shocks[0].news_day
    assert news_day is not None
    while sim.state.day < news_day:
        sim.end_day()
    (news,) = [e for e in sim.state.events if e.type == "market_news"]
    assert news.created_day == news_day
    before = copy.deepcopy(sim.state)
    with pytest.raises(DecisionError):
        sim.respond_to_event(news.id, "accept")
    assert sim.state == before


def test_requisition_after_season_free_in_engine():
    sim = _sim()
    led0 = sim.state.today_ledger()
    sim.set_headcount("front_desk", sim.state.departments["front_desk"].approved + 1)
    assert led0.lines["recruiting"] == sim.cfg.params.recruit_cost
    while sim.state.day < sim.horizon - sim.cfg.params.hire_lead_days:
        sim.end_day()
    d = sim.state.departments["front_desk"]
    out = sim.set_headcount("front_desk", d.filled + len(d.pending) + 1)
    assert out["requisitions"] == 1 and out["recruiting"] == 0.0
    assert sim.state.today_ledger().lines.get("recruiting", 0.0) == 0.0


# ---------------------------------------------------------------- the order of end_day


def test_end_day_order_walk_recorded_before_labour():
    """A walked guest gets its walk record on the night of the walk (step 4), and labour that
    night counts only the guests seated."""
    sim = _sim("delhi_city_conference")
    cap = overbook_cap(sim.cfg)
    sim.set_overbooking([{"from_night": 0, "to_night": sim.horizon - 1, "rooms": cap}])
    walked_days = 0
    while not sim.done:
        d = sim.state.day
        sim.end_day()
        ns = sim.state.night_stats[-1]
        assert ns.arrivals + ns.stayovers == sum(ns.occupied.values())
        recs = [r for r in sim.state.stays if r.reason == "walk" and r.day == d]
        assert len(recs) == ns.walked
        led = sim.state.ledger[d]
        if ns.walked:
            walked_days += 1
            assert led.lines["walk_costs"] >= ns.walked * sim.cfg.walk_package
            for r in recs:
                b = next(b for b in sim.state.bookings if b.id == r.booking_id)
                assert d in b.walked_nights
    assert walked_days > 0


def test_no_shows_released_and_never_seated():
    sim = _sim("delhi_city_conference")
    _run(sim)
    ns = [b for b in sim.state.bookings if b.status == "no_show"]
    assert ns and all(not b.conditions for b in ns)
    assert sum(n.no_shows for n in sim.state.night_stats) == len(ns)


def _first_event(sim: Simulation, kind: str) -> Event:
    while True:
        evs = [e for e in sim.state.events if e.type == kind and e.created_day == sim.state.day]
        if evs:
            return evs[0]
        sim.end_day()


@pytest.mark.parametrize(("kind", "days"), [("group_request", 3), ("complaint", 2)])
def test_answerable_days(kind, days):
    """deadline_day is the first day an item can no longer be answered: a group request is
    answerable on 3 days, a complaint on 2 (pinned call order)."""
    sim = _sim("delhi_city_conference")
    ev = _first_event(sim, kind)
    c = ev.created_day
    while sim.state.day < c + days - 1:
        sim.end_day()
        assert ev.status == "open"
    assert sim.state.day == c + days - 1 and sim.view_inbox()["open"]
    sim.end_day()
    assert ev.status == "expired"


def test_complaints_only_for_departed_stays():
    sim = _sim("delhi_city_conference")
    _run(sim)
    comps = [e for e in sim.state.events if e.type == "complaint"]
    assert comps
    by_id = {b.id: b for b in sim.state.bookings}
    for e in comps:
        b = by_id[e.params["booking_id"]]
        assert b.status == "departed" and b.conditions
        assert e.created_day == b.departure_day + 1
        reasons = [r.reason for r in sim.state.stays if r.booking_id == b.id]
        assert reasons.count("stay") + reasons.count("complaint") == 1


def test_departures_score_stays_and_survey_uses_origins():
    sim = _sim("delhi_city_conference")
    _run(sim)
    st = sim.state
    departed = [b for b in st.bookings if b.status == "departed" and b.conditions]
    stay_ids = [r.booking_id for r in st.stays if r.reason in ("stay", "complaint")]
    assert len(stay_ids) == len(set(stay_ids))
    assert {b.id for b in departed} <= set(stay_ids)
    assert all(r.origin for r in st.stays)
    assert 0.1 < len(st.survey) / len(st.stays) < 0.3


def test_labour_costs_pm_at_straight_time_and_repairs_return_next_day():
    sim = _sim("nagpur_aging_property")
    p = sim.cfg.params
    broke: set[str] = set()
    seen_minor = 0
    for _ in range(20):
        sim.end_day()
        ns = sim.state.night_stats[-1]
        assert ns.premium_hours["maintenance"] == pytest.approx(
            max(0.0, ns.work["maintenance"] - ns.capacity["maintenance"]) * 8
        )
        spare = max(0.0, ns.capacity["maintenance"] - ns.work["maintenance"]) * 8
        assert ns.pm_visits * p.pm_hours <= spare + 1e-9
        status = {r.id: r.status for r in sim.state.rooms}
        # a minor or moderate breakdown of yesterday (1-3 h, within a day's repair hours) was
        # repaired today and is sellable this morning; a major one takes three days
        assert all(status[r] == "in_service" for r in broke)
        seen_minor += len(broke)
        new = [  # today's breakdowns: no repair hour done yet
            r
            for r in sim.state.rooms
            if r.status == "out_of_order" and r.repair_hours_left == p.repair_tiers[r.tier].hours
        ]
        assert ns.breakdowns == len(new)
        broke = {r.id for r in new if r.tier != "major"}
    assert seen_minor > 0


def test_marketing_spend_is_posted_and_recorded():
    sim = _sim()
    sim.set_marketing_budget(120)
    sim.end_day()
    assert sim.state.adstock == [120]
    assert sim.state.ledger[0].lines["marketing"] == 120


def test_headcount_departments_unchanged_by_season_run():
    sim = _sim()
    _run(sim)
    assert set(sim.state.departments) == set(DEPARTMENTS)


def test_numpy_seed_matches_int_seed() -> None:
    """A numpy integer seed (RL code passes them) is the same season as the int: the history's
    seed hash used to read "np.int64(3)" and draw another last season."""
    import numpy as np

    cfg = load_scenario("goa_boutique_offseason")
    history._CACHE.clear()
    a = Simulation(cfg, np.int64(3))
    forecast_a = a.view_forecast(0, 10)  # last season's occupancy, from the seed's history
    history._CACHE.clear()
    b = Simulation(cfg, 3)
    assert type(a.seed) is int and a.seed == 3
    assert forecast_a == b.view_forecast(0, 10)


def test_overbook_error_states_the_configured_cap() -> None:
    cfg = load_scenario("goa_boutique_offseason")
    cfg = cfg.model_copy(
        update={"params": cfg.params.model_copy(update={"overbook_cap_frac": 0.2})}
    )
    sim = Simulation(cfg, 0, with_history=False)
    cap = overbook_cap(cfg)
    with pytest.raises(DecisionError, match=rf"0\.\.{cap} \(20 % of rooms\)"):
        sim.set_overbooking([{"from_night": 0, "to_night": 1, "rooms": cap + 1}])
