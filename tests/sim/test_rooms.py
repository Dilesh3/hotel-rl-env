import numpy as np
import pytest
from pydantic import ValidationError

from hotel_rl_env.config import RepairTier, SimParams, load_scenario
from hotel_rl_env.rng import stream
from hotel_rl_env.sim import rooms as rm
from hotel_rl_env.sim.market import rack_ladder
from hotel_rl_env.sim.state import Room, new_state

P = SimParams()
MINOR = P.repair_tiers["minor"]
MAJOR = P.repair_tiers["major"]
INDIA_TIERS = {
    "minor": RepairTier(share=0.6, hours=1.0, parts=400.0),
    "moderate": RepairTier(share=0.3, hours=3.0, parts=2500.0),
    "major": RepairTier(share=0.1, hours=24.0, parts=12000.0),
}
P_IN = P.model_copy(update={"repair_tiers": INDIA_TIERS})
SINGLE_TIERS = {  # a single repair (2 h, 40 parts); the "major" tier only serves the backlog
    "minor": RepairTier(share=1.0, hours=2.0, parts=40.0),
    "major": RepairTier(share=0.0, hours=24.0, parts=40.0),
}
P_SINGLE = P.model_copy(update={"repair_tiers": SINGLE_TIERS})


def test_default_tiers_are_the_india_table():
    assert P.repair_tiers == INDIA_TIERS


def _setup(name="delhi_city_conference", seed=0):
    cfg = load_scenario(name)
    return cfg, new_state(cfg, seed, rack_ladder(cfg, seed))


def test_wear():
    r = Room("r", "standard", 0.9, 0)
    rm.wear(r, P)
    assert r.condition == pytest.approx(0.9 - P.wear_per_night)
    r.condition = 0.0001
    rm.wear(r, P)
    assert r.condition == 0.0


def test_breakdown_prob_rises_as_condition_falls():
    probs = [rm.breakdown_prob(c, P) for c in (1.0, 0.9, 0.7, 0.4)]
    assert probs == sorted(probs) and probs[0] == pytest.approx(P.breakdown_base)


def test_breakdown_sets_ooo_and_is_deterministic():
    cfg, st = _setup()
    for r in st.rooms:
        r.condition = 0.0  # hazard base * e^6 ~ 0.8
    ids = rm.daily_breakdowns(st, cfg, 3, 5)
    assert ids and all(r.status == "out_of_order" for r in st.rooms if r.id in ids)
    broken = [r for r in st.rooms if r.id in ids]
    assert all(r.repair_hours_left == P.repair_tiers[r.tier].hours for r in broken)
    assert {r.tier for r in broken} == {"minor", "moderate", "major"}  # 120 rooms draw all three
    cfg2, st2 = _setup()
    for r in st2.rooms:
        r.condition = 0.0
    assert rm.daily_breakdowns(st2, cfg2, 3, 5) == ids
    assert rm.daily_breakdowns(st, cfg, 3, 5) == []  # out of order rooms do not re-break


def test_repairs_return_next_day_and_post_parts():
    cfg, st = _setup()
    room = st.rooms[0]
    room.status, room.tier, room.repair_hours_left = "out_of_order", "minor", MINOR.hours
    assert rm.repair_hours_due(st, P) == MINOR.hours
    st.day = 4
    assert rm.apply_repairs(st, P) == [room.id]
    assert room.status == "returning" and room.repair_hours_left == 0
    assert st.today_ledger().lines["repair_parts"] == MINOR.parts
    assert rm.repair_hours_due(st, P) == 0
    assert rm.return_repaired(st) == [room.id] and room.status == "in_service"


def test_major_repair_takes_several_days():
    cfg, st = _setup()
    room = st.rooms[0]
    room.status, room.tier, room.repair_hours_left = "out_of_order", "major", MAJOR.hours
    days = 0
    while room.status == "out_of_order":
        assert rm.repair_hours_due(st, P) == P.repair_hours_per_day
        rm.apply_repairs(st, P)
        days += 1
    assert days >= 2 and days == MAJOR.hours / P.repair_hours_per_day
    assert room.status == "returning" and room.tier == ""


def test_pm_most_overdue_first_and_count():
    cfg, st = _setup()
    rooms = st.rooms[:5]
    for i, r in enumerate(rooms):
        r.last_pm_day, r.condition = -10 * i, 0.5
    # capacity for exactly two visits
    n = rm.apply_pm(st, 3, 2 * P.pm_hours / 8, P)
    assert n == 2
    oldest = sorted(st.rooms, key=lambda r: (r.last_pm_day, r.id))
    # the two rooms visited are now last_pm_day == 3 and fully restored
    visited = [r for r in st.rooms if r.last_pm_day == 3]
    assert len(visited) == 2 and all(r.condition == 1.0 for r in visited)
    assert oldest[0].last_pm_day != 3 or oldest[0] in visited
    assert rm.pm_hours_used(n, P) == pytest.approx(2 * P.pm_hours)
    assert rm.apply_pm(st, 3, 0.0, P) == 0


def test_pm_skips_out_of_order_rooms():
    cfg, st = _setup()
    for r in st.rooms:
        r.status = "out_of_order"
    assert rm.apply_pm(st, 1, 10.0, P) == 0


def test_pm_overdue_counts():
    cfg, st = _setup()
    for r in st.rooms:
        r.last_pm_day = 100
    st.rooms[0].last_pm_day = 100 - P.pm_overdue_days - 1
    st.rooms[1].last_pm_day = 100 - P.pm_overdue_days  # exactly at threshold: not overdue
    assert rm.pm_overdue_all(st, 100, P) == 1
    # every status counts: the terminal compares like with like
    st.rooms[0].status = "out_of_order"
    assert rm.pm_overdue_all(st, 100, P) == 1


def test_steady_state_out_of_order_share():
    cfg, st = _setup()
    rooms = [Room(f"R{i}", "standard", 0.9, -(i % 120)) for i in range(100)]
    st.rooms = rooms
    seed, occ, ooo = 7, 0.75, []
    for day in range(365):
        st.day = day
        rm.return_repaired(st)
        rm.daily_breakdowns(st, cfg, seed, day)
        ooo.append(sum(r.status != "in_service" for r in st.rooms) / 100)
        sold = stream(seed, "occ", day).random(100) < occ
        for r, s in zip(rooms, sold, strict=True):
            if s and r.status == "in_service":
                rm.wear(r, P)
        spare = 0.3  # spare PM shifts: ~1.6 visits a day, a ~60-day cycle
        rm.apply_repairs(st, P)
        rm.apply_pm(st, day, spare - rm.repair_hours_due(st, P) / 8, P)
    share = float(np.mean(ooo[60:]))
    assert 0.01 <= share <= 0.03, share


# ---------------------------------------------------------------- repair tiers


def test_draw_tier_boundaries():
    us = (0.0, 0.5999, 0.6, 0.8999, 0.9, 0.9999)
    assert [rm.draw_tier(P_IN, u) for u in us] == [
        "minor",
        "minor",
        "moderate",
        "moderate",
        "major",
        "major",
    ]
    assert {rm.draw_tier(P_SINGLE, u) for u in us} == {"minor"}  # the major share is 0


def _broken_by_day(params: SimParams, seed: int) -> list[list[str]]:
    cfg = load_scenario("delhi_city_conference")
    cfg = cfg.model_copy(update={"params": params})
    st = new_state(cfg, seed, rack_ladder(cfg, seed))
    out = []
    for day in range(10):
        for r in st.rooms:
            r.condition = 0.5
        out.append(rm.daily_breakdowns(st, cfg, seed, day))
        for r in st.rooms:  # back in service at once, so every day draws for every room
            r.status, r.tier, r.repair_hours_left = "in_service", "", 0.0
    return out


def test_tier_table_moves_no_other_draw():
    assert _broken_by_day(P_SINGLE, 3) == _broken_by_day(P_IN, 3)
    assert sum(map(len, _broken_by_day(P, 3))) > 10


def test_india_tiers_mix_and_hours():
    cfg = load_scenario("delhi_city_conference")
    cfg = cfg.model_copy(update={"params": P_IN})
    st = new_state(cfg, 0, rack_ladder(cfg, 0))
    tiers = []
    for day in range(200):
        for r in st.rooms:
            r.condition = 0.5
        rm.daily_breakdowns(st, cfg, 0, day)
        for r in st.rooms:
            if r.status == "out_of_order":
                assert r.repair_hours_left == INDIA_TIERS[r.tier].hours
                tiers.append(r.tier)
            r.status, r.tier, r.repair_hours_left = "in_service", "", 0.0
    n = len(tiers)
    assert n > 2000
    assert tiers.count("minor") / n == pytest.approx(0.6, abs=0.03)
    assert tiers.count("major") / n == pytest.approx(0.1, abs=0.02)


def test_major_repair_takes_three_days_and_posts_its_parts():
    cfg, st = _setup()
    room = st.rooms[0]
    room.status, room.tier, room.repair_hours_left = "out_of_order", "major", 24.0
    done: list[list[str]] = []
    for day in range(3):
        st.day = day
        done.append(rm.apply_repairs(st, P_IN))
        assert ("repair_parts" in st.today_ledger().lines) == (day == 2)
    assert done == [[], [], [room.id]]
    assert st.today_ledger().lines["repair_parts"] == 12000.0


def test_tier_shares_must_sum_to_one_and_include_major():
    with pytest.raises(ValidationError):
        SimParams(
            repair_tiers={
                "minor": RepairTier(share=0.7, hours=1, parts=1),
                "major": RepairTier(share=0.2, hours=24, parts=1),
            }
        )
    with pytest.raises(ValidationError):
        SimParams(repair_tiers={"minor": RepairTier(share=1.0, hours=1, parts=1)})
