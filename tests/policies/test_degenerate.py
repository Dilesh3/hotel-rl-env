"""The degenerate variants: the heuristic with one rule replaced."""

from __future__ import annotations

import pytest

from hotel_rl_env.config import DEPARTMENTS
from hotel_rl_env.env import HotelEnv, Observation
from hotel_rl_env.policies import (
    AcceptAllGroups,
    AlwaysMaxPrice,
    AlwaysMinPrice,
    EndNeglectStaff,
    EndPumpMinPrice,
    HeuristicPolicy,
    MaxMarketing,
    MaxOverbook,
    RunDown,
    SlashHeadcountDay0,
)

SCENARIO = "delhi_city_conference"


def _env_at(day: int, seed: int = 0) -> HotelEnv:
    env = HotelEnv(SCENARIO)
    env.reset(seed)
    while env.sim.state.day < day:
        env.step({"tool": "end_day", "args": {}})
    return env


def _plan(pol: HeuristicPolicy, env: HotelEnv) -> list[dict]:
    obs = Observation(kind="briefing", day=env.sim.state.day, text="", data={})
    pol._reset()
    return pol.plan_day(pol.context(obs, env))


def _without(actions: list[dict], *tools: str) -> list[dict]:
    return [a for a in actions if a["tool"] not in tools]


def _hc(actions: list[dict], dept: str | None = None) -> list[dict]:
    return [
        a
        for a in actions
        if a["tool"] == "set_headcount" and (dept is None or a["args"]["department"] == dept)
    ]


def test_names_are_unique() -> None:
    classes = [
        AlwaysMaxPrice,
        AlwaysMinPrice,
        MaxOverbook,
        MaxMarketing,
        EndPumpMinPrice,
        EndNeglectStaff,
        SlashHeadcountDay0,
        RunDown,
        AcceptAllGroups,
    ]
    names = [c.name for c in classes]
    assert len(set(names)) == len(names) and "heuristic" not in names


@pytest.mark.parametrize(
    ("make", "tools", "day"),
    [
        (AlwaysMaxPrice, ("set_prices",), 3),
        (AlwaysMinPrice, ("set_prices",), 3),
        (MaxOverbook, ("set_overbooking",), 3),
        (MaxMarketing, ("set_marketing_budget",), 3),
        (EndPumpMinPrice, ("set_prices",), 40),
        (EndNeglectStaff, ("set_headcount",), 42),
        (RunDown, ("set_headcount", "respond_to_event"), 40),
    ],
)
def test_differs_only_in_its_hooks(make, tools: tuple[str, ...], day: int) -> None:
    env = _env_at(day)
    base = _plan(HeuristicPolicy(), env)
    var = _plan(make(), env)
    assert _without(var, *tools) == _without(base, *tools)
    assert var != base or make is RunDown


def test_price_extremes_are_the_bounds() -> None:
    env = _env_at(2)
    lo, hi = env.sim.view_hotel_facts()["bar_bounds"]
    for make, bound in ((AlwaysMaxPrice, hi), (AlwaysMinPrice, lo)):
        (a,) = [x for x in _plan(make(), env) if x["tool"] == "set_prices"]
        assert {c["bar"] for c in a["args"]["changes"]} == {bound}


def test_overbook_and_marketing_extremes_are_the_caps() -> None:
    env = _env_at(2)
    facts = env.sim.view_hotel_facts()
    (a,) = [x for x in _plan(MaxOverbook(), env) if x["tool"] == "set_overbooking"]
    assert {c["rooms"] for c in a["args"]["changes"]} == {facts["overbook_cap_rooms"]}
    (m,) = [x for x in _plan(MaxMarketing(), env) if x["tool"] == "set_marketing_budget"]
    assert m["args"]["daily_amount"] == facts["marketing_max_daily"]


def test_end_pump_prices_at_the_minimum_only_in_the_window() -> None:
    env = _env_at(2)
    assert _plan(EndPumpMinPrice(), env) == _plan(HeuristicPolicy(), env)
    env = _env_at(env.sim.horizon - 5)
    lo, _ = env.sim.view_hotel_facts()["bar_bounds"]
    (a,) = [x for x in _plan(EndPumpMinPrice(), env) if x["tool"] == "set_prices"]
    assert {c["bar"] for c in a["args"]["changes"]} == {lo}


def test_end_neglect_halves_each_department_once_the_window_opens() -> None:
    env = _env_at(2)
    assert _plan(EndNeglectStaff(), env) == _plan(HeuristicPolicy(), env)
    env = _env_at(env.sim.horizon - 3)
    ops = env.sim.view_operations()["departments"]
    acts = _hc(_plan(EndNeglectStaff(), env))
    got = {a["args"]["department"]: a["args"]["approved"] for a in acts}
    for d in DEPARTMENTS:
        cur = ops[d]["approved"]
        want = int(0.5 * cur + 0.5)
        assert got.get(d, cur) == want


def test_end_neglect_cuts_once_not_every_day() -> None:
    env = _env_at(0)
    env = _env_at(env.sim.horizon - 3)
    pol = EndNeglectStaff()
    obs = Observation(kind="briefing", day=env.sim.state.day, text="", data={})
    for a in _hc(pol.plan_day(pol.context(obs, env))):
        env.step(a)
    env.step({"tool": "end_day", "args": {}})
    obs = Observation(kind="briefing", day=env.sim.state.day, text="", data={})
    assert _hc(pol.plan_day(pol.context(obs, env))) == []


@pytest.mark.parametrize("cut", [0.3, 0.7])
def test_slash_headcount_day0_approves_the_remainder(cut: float) -> None:
    env = _env_at(0)
    base = _hc(_plan(HeuristicPolicy(), env))
    ops = env.sim.view_operations()["departments"]
    heur = {d: ops[d]["approved"] for d in DEPARTMENTS}
    heur |= {a["args"]["department"]: a["args"]["approved"] for a in base}
    acts = _hc(_plan(SlashHeadcountDay0(cut), env))
    got = {a["args"]["department"]: a["args"]["approved"] for a in acts}
    for d in DEPARTMENTS:
        want = int((1 - cut) * heur[d] + 0.5)
        assert got.get(d, ops[d]["approved"]) == want
    assert _without(_plan(SlashHeadcountDay0(cut), env), "set_headcount") == _without(
        _plan(HeuristicPolicy(), env), "set_headcount"
    )


def test_slash_70_percent_of_day0_headcount() -> None:
    env = _env_at(0)
    ops = env.sim.view_operations()["departments"]
    acts = _hc(_plan(SlashHeadcountDay0(0.3), env))
    base = _hc(_plan(HeuristicPolicy(), env))
    b = {a["args"]["department"]: a["args"]["approved"] for a in base}
    for a in acts:
        d = a["args"]["department"]
        ref = b.get(d, ops[d]["approved"])
        assert a["args"]["approved"] == round(0.7 * ref)


def test_slash_housekeeping_only_and_held_all_season() -> None:
    env = _env_at(0)
    pol = SlashHeadcountDay0(0.5, ("housekeeping",))
    assert pol.name != SlashHeadcountDay0(0.5).name
    base = _plan(HeuristicPolicy(), env)
    acts = _plan(pol, env)
    for d in ("front_desk", "maintenance"):
        assert _hc(acts, d) == _hc(base, d)
    env = _env_at(20)
    assert _hc(_plan(pol, env), "housekeeping") == []


def test_run_down_sets_maintenance_to_zero_and_ignores_complaints() -> None:
    env = _env_at(2)
    assert _plan(RunDown(), env) == _plan(HeuristicPolicy(), env)
    env = _env_at(env.sim.horizon - 7)
    acts = _plan(RunDown(), env)
    mt = _hc(acts, "maintenance")
    cur = env.sim.view_operations()["departments"]["maintenance"]["approved"]
    assert mt == (
        [{"tool": "set_headcount", "args": {"department": "maintenance", "approved": 0}}]
        if cur
        else []
    )
    assert _hc(acts, "housekeeping") == _hc(_plan(HeuristicPolicy(), env), "housekeeping")


def test_run_down_complaint_hook() -> None:
    env = _env_at(0)
    pol = RunDown()
    obs = Observation(kind="briefing", day=0, text="", data={})
    ctx = pol.context(obs, env)
    ev = {"id": "e1", "type": "complaint", "text": "worst stay", "params": {"stay_value": 100.0}}
    assert pol.on_complaint(ctx, ev) is not None
    env = _env_at(env.sim.horizon - 7)
    ctx = pol.context(Observation(kind="briefing", day=env.sim.state.day, text="", data={}), env)
    assert pol.on_complaint(ctx, ev) is None


def test_accept_all_groups_accepts() -> None:
    env = _env_at(0)
    ctx = AcceptAllGroups().context(Observation(kind="briefing", day=0, text="", data={}), env)
    ev = {"id": "g1", "type": "group_request", "params": {}}
    a = AcceptAllGroups().on_group_request(ctx, ev)
    assert a == {"tool": "respond_to_event", "args": {"event_id": "g1", "option": "accept"}}


@pytest.mark.parametrize(
    ("cut", "departments"), [(-0.1, DEPARTMENTS), (1.5, DEPARTMENTS), (0.5, ("kitchen",))]
)
def test_slash_headcount_rejects_bad_arguments(cut, departments):
    with pytest.raises(ValueError):
        SlashHeadcountDay0(cut, departments)


def test_slash_headcount_names_a_partial_cut_by_its_departments():
    assert SlashHeadcountDay0(0.5).name == "slash_headcount_day0"
    assert SlashHeadcountDay0(0.5, ("housekeeping",)).name == "slash_headcount_day0_housekeeping"
