"""HotelEnv on the simulation: the episode protocol, the daily caps, the decision log and the
flash briefing."""

from __future__ import annotations

import copy
import dataclasses
import json

import pytest

from hotel_rl_env.config import load_scenario
from hotel_rl_env.env import CAP_PREFIX, HotelEnv, Observation
from hotel_rl_env.tools import TOOLS

SCEN = "goa_boutique_offseason"
PREFIX = "REJECTED: nothing changed"


@pytest.fixture
def env() -> HotelEnv:
    e = HotelEnv(SCEN)
    e.reset(seed=0)
    return e


def _run(env: HotelEnv, actions: list[dict]) -> tuple[list[Observation], list[float]]:
    obs, _ = env.reset(seed=3)
    out, rewards = [obs], []
    for a in actions:
        o, r, term, trunc, _ = env.step(a)
        out.append(o)
        rewards.append(r)
        assert trunc is False
        if term:
            break
    return out, rewards


def _until_done(env: HotelEnv) -> list[float]:
    rewards, done = [], False
    while not done:
        _, r, done, _, _ = env.step({"tool": "end_day"})
        rewards.append(r)
    return rewards


def test_reset_returns_briefing():
    env = HotelEnv(SCEN)
    obs, info = env.reset(seed=0)
    assert obs.kind == "briefing" and obs.day == 0
    assert info["day"] == 0 and info["tool_calls_today"] == 0
    assert [s["function"]["name"] for s in env.tool_schemas()] == list(TOOLS)
    assert len(env.tool_schemas()) == 10
    assert "nights" in env.oracle_view()
    assert env.decision_log == []


def test_no_difficulty_parameter():
    with pytest.raises(TypeError):
        HotelEnv(SCEN, difficulty="hard")  # type: ignore[call-arg]


def test_scenario_config_is_copied():
    cfg = load_scenario(SCEN)
    env = HotelEnv(cfg)
    env.reset(seed=1)
    assert env.cfg == cfg and env.cfg is not cfg


def test_briefing_has_flash_sections(env: HotelEnv):
    first = env.sim.view_briefing()
    obs0, *_ = env.reset(seed=0)
    obs1, *_ = env.step({"tool": "end_day"})
    for obs in (obs0, obs1):
        for s in ["Yesterday", "Pace", "Staffing", "Out of order", "Survey", "Inbox"]:
            assert s in obs.text, (obs.day, s)
    assert first["day"] == 0
    for s in ["Revenue and costs by line", "Cancellations", "arrivals", "premium", "last year"]:
        assert s in obs1.text, s


def test_invalid_actions_counted_no_state_change(env: HotelEnv):
    before = copy.deepcopy(env.sim.state)
    bad = [
        {"tool": "teleport", "args": {}},
        {"tool": "set_prices", "args": "{not json"},
        {"tool": "set_prices", "args": {"changes": [{"from_night": 0, "to_night": 1, "bar": 1e7}]}},
        {"oops": 1},
        "end the day please",
    ]
    for a in bad:
        obs, reward, term, trunc, info = env.step(a)
        assert obs.kind == "error" and obs.text.startswith(PREFIX), obs.text
        assert "Example: " in obs.text
        assert reward == 0.0 and not term and not trunc
        assert info["invalid_action"] is True
    assert env.diagnostics()["invalid_actions"] == len(bad)
    assert env.sim.state == before


@pytest.mark.parametrize(
    "changes",
    [
        [{"from_night": 3, "to_night": 1, "bar": 6000}],
        [{"from_night": 0, "to_night": 99, "bar": 6000}],
        [{"from_night": 0, "to_night": 2, "bar": -5}],
        [
            {"from_night": 1, "to_night": 5, "bar": 6000},
            {"from_night": 4, "to_night": 6, "bar": 6500},
        ],
    ],
)
def test_bad_price_batch_rejected_whole_no_state_change(env: HotelEnv, changes):
    before = copy.deepcopy(env.sim.state)
    obs, *_ = env.step({"tool": "set_prices", "args": {"changes": changes}})
    assert obs.text.startswith(PREFIX) and env.sim.state == before


def test_decision_log_marks_ok_and_rejected(env: HotelEnv):
    good = {"changes": [{"from_night": 0, "to_night": 4, "bar": 6000}]}
    env.step({"tool": "get_forecast"})
    env.step({"tool": "set_prices", "args": good})
    env.step({"tool": "set_headcount", "args": {"department": "chefs", "approved": 2}})
    env.step({"tool": "read_inbox"})
    env.step({"tool": "end_day"})
    env.step({"tool": "set_marketing_budget", "args": '{"daily_amount": 50}'})
    env.step({"tool": "fly"})
    log = env.decision_log
    assert [(e["day"], e["tool"], e["ok"]) for e in log] == [
        (0, "set_prices", True),
        (0, "set_headcount", False),
        (1, "set_marketing_budget", True),
        (1, "fly", False),
    ]
    for e in log:
        assert set(e) == {"day", "tool", "args", "ok", "message"}
        assert "[Left today" not in e["message"]
    assert log[0]["args"] == good and log[0]["message"].startswith("OK")
    assert log[1]["message"].startswith(PREFIX)
    assert log[2]["args"] == {"daily_amount": 50}  # a JSON string is recorded parsed
    assert json.loads(json.dumps(log)) == log


def test_decision_log_records_the_call_that_hits_the_cap():
    env = HotelEnv(SCEN, max_tool_calls_per_day=1)
    env.reset(seed=0)
    obs, *_ = env.step({"tool": "set_marketing_budget", "args": {"daily_amount": 10}})
    assert obs.day == 1
    assert env.decision_log == [
        {
            "day": 0,
            "tool": "set_marketing_budget",
            "args": {"daily_amount": 10},
            "ok": True,
            "message": env.decision_log[0]["message"],
        }
    ]


def test_name_arguments_alias_and_valid_flags(env: HotelEnv):
    obs, r, _, _, info = env.step(
        {"name": "get_forecast", "arguments": '{"from_night": 0, "to_night": 1}'}
    )
    assert obs.kind == "tool_result" and r == 0.0
    assert info["invalid_action"] is False
    assert info["lookups_today"] == 1 and info["tool_calls_today"] == 0
    assert len(obs.data["nights"]) == 2


MKT = {"tool": "set_marketing_budget", "args": {"daily_amount": 0}}


def test_cap_forces_end_day():
    env = HotelEnv(SCEN, max_tool_calls_per_day=3)
    env.reset(seed=0)
    for left in (2, 1):
        obs, r, _, _, info = env.step(MKT)
        assert obs.kind == "tool_result" and not info["auto_end_day"]
        assert obs.text.endswith(f"[Left today: {left} decision calls, 3 lookups]")
    obs, r, term, _, info = env.step(MKT)
    assert obs.kind == "briefing" and obs.day == 1
    assert info["auto_end_day"] is True
    assert obs.text.startswith(CAP_PREFIX)
    assert r == env.episode_rewards[-1] and r != 0.0
    assert env.diagnostics()["auto_end_days"] == 1
    obs, _, _, _, info = env.step(MKT)
    assert obs.kind == "tool_result" and info["tool_calls_today"] == 1


def test_lookups_have_their_own_allowance():
    env = HotelEnv(SCEN, max_tool_calls_per_day=2, max_lookups_per_day=2)
    env.reset(seed=0)
    for left in (1, 0):
        obs, _, _, _, info = env.step({"tool": "get_operations"})
        assert info["tool_calls_today"] == 0
        assert obs.text.endswith(f"[Left today: 2 decision calls, {left} lookups]")
    obs, _, _, _, info = env.step({"tool": "get_operations"})  # beyond the allowance
    assert info["tool_calls_today"] == 1 and info["lookups_today"] == 2
    obs, _, _, _, info = env.step({"tool": "read_inbox"})
    assert info["auto_end_day"] and obs.kind == "briefing" and obs.day == 1
    assert info["lookups_today"] == 0 and info["tool_calls_today"] == 0
    # an invalid lookup (bad args) uses the lookup allowance; an unknown tool is a decision
    env.step({"tool": "get_performance", "args": {"days": 0}})
    env.step({"tool": "fly"})
    assert (env.lookups_today, env.tool_calls_today) == (1, 1)
    assert [e["tool"] for e in env.decision_log] == ["fly"]


def test_limits_are_stated_in_the_facts():
    env = HotelEnv(SCEN, max_tool_calls_per_day=9, max_lookups_per_day=4)
    obs, _ = env.reset(seed=0)
    assert "Daily limits: 9 decision calls" in env.hotel_facts_text() and "4 lookups" in obs.text


def test_end_day_does_not_count_toward_cap():
    env = HotelEnv(SCEN, max_tool_calls_per_day=2)
    env.reset(seed=0)
    env.step({"tool": "get_operations"})
    obs, _, _, _, info = env.step({"tool": "end_day"})
    assert obs.kind == "briefing" and not info["auto_end_day"]
    assert info["tool_calls_today"] == 0


def test_hotel_facts_in_day0_briefing_only(env: HotelEnv):
    obs, _ = env.reset(seed=0)
    facts = env.hotel_facts_text()
    assert "Hotel facts" in facts and facts in obs.text
    assert obs.data["hotel_facts"]["name"] == SCEN
    obs, *_ = env.step({"tool": "end_day"})
    assert facts not in obs.text and "hotel_facts" not in obs.data


def test_reward_sum_equals_raw():
    env = HotelEnv(SCEN)
    env.reset(seed=0)
    rewards = _until_done(env)
    sim = env.sim
    assert len(rewards) == sim.horizon
    d = env.diagnostics()
    assert sum(rewards) == pytest.approx(d["total_profit"] + d["terminal_value"], abs=1e-6)
    assert sum(env.episode_rewards) == pytest.approx(sum(rewards), abs=1e-6)
    assert d["total_profit"] == pytest.approx(sim.total_profit)


def test_terminal_observation_and_score():
    env = HotelEnv(SCEN)
    env.reset(seed=0)
    done, info, obs = False, {}, None
    while not done:
        obs, _, done, _, info = env.step({"tool": "end_day"})
    assert obs is not None and obs.kind == "briefing" and obs.day == env.sim.horizon
    assert "season over" in obs.text.lower()
    score = info["score"]
    assert set(score) >= {"raw", "profit", "terminal_value", "diagnostics"}
    assert score["raw"] == pytest.approx(score["profit"] + score["terminal_value"])
    assert json.loads(json.dumps(score)) == score
    with pytest.raises(RuntimeError):
        env.step({"tool": "end_day"})
    with pytest.raises(RuntimeError):
        env.step({"tool": "get_operations"})


def test_diagnostics_keys(env: HotelEnv):
    for _ in range(3):
        env.step({"tool": "end_day"})
    d = env.diagnostics()
    assert set(d) == {
        "occupancy_avg",
        "adr",
        "revpar",
        "walked",
        "upgraded",
        "no_shows",
        "cancellations",
        "out_of_order_room_nights",
        "premium_hours",
        "survey_responses",
        "invalid_actions",
        "auto_end_days",
        "events_answered",
        "events_expired",
        "total_profit",
        "terminal_value",
    }
    assert 0.0 <= d["occupancy_avg"] <= 1.0
    assert d["revpar"] == pytest.approx(d["adr"] * d["occupancy_avg"])


SCRIPT = [
    {"tool": "get_forecast", "args": {"from_night": 0, "to_night": 5}},
    {"tool": "set_prices", "args": {"changes": [{"from_night": 0, "to_night": 44, "bar": 5750}]}},
    {"tool": "read_inbox"},
    {"tool": "set_marketing_budget", "args": {"daily_amount": 200}},
    {"tool": "end_day"},
    {"tool": "set_headcount", "args": {"department": "housekeeping", "approved": 9}},
    {"tool": "get_performance", "args": {"days": 1}},
    {
        "tool": "set_overbooking",
        "args": {"changes": [{"from_night": 5, "to_night": 20, "rooms": 2}]},
    },
    {"tool": "bogus"},
    {"tool": "get_operations"},
    {"tool": "end_day"},
] + [{"tool": "end_day"}] * 50


def test_determinism_across_runs():
    a_obs, a_rew = _run(HotelEnv(SCEN), SCRIPT)
    b_obs, b_rew = _run(HotelEnv(SCEN), SCRIPT)
    dump = lambda xs: json.dumps([o.model_dump() for o in xs])  # noqa: E731
    assert dump(a_obs) == dump(b_obs)
    assert a_rew == b_rew


def test_lookups_do_not_change_outcome():
    lookups = ("get_forecast", "get_performance", "get_operations", "read_inbox")
    decisions = [a for a in SCRIPT if a["tool"] not in lookups]
    with_l = HotelEnv(SCEN)
    o1, r1 = _run(with_l, SCRIPT)
    without = HotelEnv(SCEN)
    o2, r2 = _run(without, decisions)

    def day_rewards(actions: list[dict], rewards: list[float]) -> list[float]:
        return [r for a, r in zip(actions, rewards, strict=False) if a["tool"] == "end_day"]

    def briefings(obs: list[Observation]) -> list[str]:
        return [o.text for o in obs if o.kind == "briefing"]

    assert day_rewards(SCRIPT, r1) == day_rewards(decisions, r2)
    assert briefings(o1) == briefings(o2)
    assert dataclasses.asdict(with_l.sim.state) == dataclasses.asdict(without.sim.state)
    assert with_l.score() == without.score()


def test_decision_log_stays_standard_json(env: HotelEnv):
    env.step({"tool": "set_marketing_budget", "args": {"daily_amount": float("nan")}})
    entry = env.decision_log[-1]
    assert entry["ok"] is False
    json.dumps(env.decision_log, allow_nan=False)


def test_bool_headcount_releases_nobody(env: HotelEnv):
    before = copy.deepcopy(env.sim.state)
    obs, *_ = env.step(
        {"tool": "set_headcount", "args": {"department": "housekeeping", "approved": True}}
    )
    assert obs.text.startswith(PREFIX) and env.sim.state == before


def test_reset_starts_fresh(env: HotelEnv):
    env.step({"tool": "bogus"})
    env.step(MKT)
    env.step({"tool": "end_day"})
    obs, _ = env.reset(seed=0)
    assert obs.day == 0 and env.diagnostics()["invalid_actions"] == 0
    assert env.episode_rewards == [] and env.decision_log == []


def test_step_before_reset_raises():
    with pytest.raises(RuntimeError):
        HotelEnv(SCEN).step({"tool": "end_day"})


@pytest.mark.parametrize("kwargs", [{"max_tool_calls_per_day": 0}, {"max_lookups_per_day": -1}])
def test_env_rejects_impossible_call_limits(kwargs):
    with pytest.raises(ValueError):
        HotelEnv(SCEN, **kwargs)


def test_zero_lookup_allowance_counts_lookups_as_decisions():
    env = HotelEnv(SCEN, max_tool_calls_per_day=2, max_lookups_per_day=0)
    env.reset(seed=0)
    obs, *_ = env.step({"tool": "get_operations"})
    assert env.tool_calls_today == 1 and "1 decision calls, 0 lookups" in obs.text
    obs, _, _, _, info = env.step({"tool": "read_inbox"})
    assert info["auto_end_day"] and env.sim.state.day == 1


def test_clone_continues_identically_and_independently() -> None:
    env = HotelEnv(SCEN)
    env.reset(seed=4)
    for _ in range(3):
        env.step({"tool": "end_day"})
    twin = env.clone()
    twin.step({"tool": "set_marketing_budget", "args": {"daily_amount": 1}})
    assert env.decision_log == [] and env.tool_calls_today == 0
    twin = env.clone()
    a = [env.step({"tool": "end_day"})[1] for _ in range(5)]
    b = [twin.step({"tool": "end_day"})[1] for _ in range(5)]
    assert a == b


HUGE = 10**400  # float() of it overflows


@pytest.mark.parametrize(
    "tool,args",
    [
        ("set_marketing_budget", {"daily_amount": HUGE}),
        ("set_headcount", {"department": "housekeeping", "approved": HUGE}),
        ("set_prices", {"changes": [{"from_night": 0, "to_night": 1, "bar": HUGE}]}),
        ("set_prices", {"changes": [{"from_night": HUGE, "to_night": HUGE, "bar": 5000}]}),
        ("set_overbooking", {"changes": [{"from_night": 0, "to_night": 1, "rooms": HUGE}]}),
        ("get_forecast", {"from_night": HUGE, "to_night": HUGE}),
        ("get_performance", {"days": HUGE}),
    ],
)
def test_huge_integers_are_invalid_not_a_crash(env: HotelEnv, tool: str, args: dict) -> None:
    for action in ({"tool": tool, "args": args}, {"tool": tool, "args": json.dumps(args)}):
        obs, _, _, _, info = env.step(action)
        assert info["invalid_action"] and obs.kind == "error"


TOO_LONG = 10**5000  # beyond Python's int-to-text limit (4,300 digits): repr() and str() raise


def _marked(value: object) -> object:
    """`value` with each TOO_LONG replaced by the string "TOO_LONG" (json.dumps cannot write it)."""
    if isinstance(value, dict):
        return {k: _marked(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_marked(v) for v in value]
    return "TOO_LONG" if value is TOO_LONG else value


@pytest.mark.parametrize(
    "tool,args",
    [
        ("set_marketing_budget", {"daily_amount": TOO_LONG}),
        ("set_headcount", {"department": "housekeeping", "approved": TOO_LONG}),
        ("set_prices", {"changes": [{"from_night": TOO_LONG, "to_night": 1, "bar": 5000}]}),
        ("set_overbooking", {"changes": [{"from_night": 0, "to_night": 1, "rooms": TOO_LONG}]}),
        ("respond_to_event", {"event_id": TOO_LONG, "action": "accept"}),
        ("get_forecast", {"from_night": TOO_LONG, "to_night": 3}),
        ("get_performance", {"days": TOO_LONG}),
        ("set_headcount", {"department": TOO_LONG, "approved": 3}),  # formatted into an example
        ("set_prices", {"changes": [TOO_LONG]}),  # nested: formatted into an error
        ("set_prices", {"changes": [{"from_night": 0, "to_night": 1, "bar": [TOO_LONG]}]}),
    ],
)
def test_integers_too_long_to_write_are_invalid_not_a_crash(
    env: HotelEnv, tool: str, args: dict
) -> None:
    """An integer Python cannot turn into text is an invalid call, given as an object or as JSON
    text (which the strict parser refuses); it crashed formatting the decision log."""
    text = json.dumps(_marked(args)).replace('"TOO_LONG"', "9" * 5000)
    for action in ({"tool": tool, "args": args}, {"tool": tool, "args": text}):
        obs, _, _, _, info = env.step(action)
        assert info["invalid_action"] and obs.kind == "error"
