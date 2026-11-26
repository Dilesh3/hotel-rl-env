"""The LLM agent runner driven by ScriptedBackend. No network calls."""

from __future__ import annotations

import itertools
import json

import pytest

from hotel_rl_env.chat import chat_env
from hotel_rl_env.chat.chat_env import NUDGE, SKIPPED
from hotel_rl_env.chat.context import build_day_messages
from hotel_rl_env.chat.memory import MEMORY_TOOLS
from hotel_rl_env.chat.prompt import system_prompt
from hotel_rl_env.chat.types import AssistantTurn, ToolCall
from hotel_rl_env.config import load_scenario
from hotel_rl_env.env import CAP_PREFIX, HotelEnv
from hotel_rl_env.llm import runner
from hotel_rl_env.llm.runner import LLMAgent
from hotel_rl_env.llm.scripted import ScriptedBackend
from hotel_rl_env.trajectory import TrajectoryWriter

_ids = itertools.count()
SET_PRICES = '{"changes": [{"from_night": 0, "to_night": 2, "bar": 6000}]}'


def tc(name: str, args: str = "{}") -> ToolCall:
    return ToolCall(id=f"call_{next(_ids)}", name=name, arguments=args)


def turn(*calls: ToolCall, reasoning: str = "", content: str = "") -> AssistantTurn:
    return AssistantTurn(
        content=content,
        reasoning=reasoning,
        tool_calls=list(calls),
        usage={"completion_tokens": 3},
        raw={},
    )


def short_env(horizon: int = 3, cap: int = 15, lookups: int | None = None) -> HotelEnv:
    cfg = load_scenario("goa_boutique_offseason").model_copy(update={"horizon_days": horizon})
    return HotelEnv(cfg, max_tool_calls_per_day=cap, max_lookups_per_day=lookups)


def run(backend: ScriptedBackend, env: HotelEnv | None = None, **kw: object):
    agent = LLMAgent(backend, **kw)  # type: ignore[arg-type]
    writer = TrajectoryWriter(None)
    env = env or short_env()
    result = agent.run_episode(env, seed=0, writer=writer, compute_baselines=False)
    return agent, env, writer.records, result


def tool_msgs(messages: list[dict]) -> list[dict]:
    return [m for m in messages if m["role"] == "tool"]


# --------------------------------------------------------------------------- prompts


def test_system_prompt_and_note_schema() -> None:
    assert "Respond only with tool calls." in system_prompt()
    assert len(system_prompt().split()) <= 380
    assert MEMORY_TOOLS[0] == "write_note"
    env = short_env()
    env.reset(0)
    msgs = build_day_messages(env, ["Day 0: note A"], "Day 0: plan B")
    assert msgs[0]["role"] == "system" and msgs[0]["content"].startswith(system_prompt())
    assert msgs[0]["content"].endswith(env.hotel_facts_text())
    user = msgs[1]["content"]
    assert msgs[1]["role"] == "user"
    assert "Day 0: note A" in user and "Day 0: plan B" in user


# --------------------------------------------------------------------------- full episode


def test_runner_scripted_episode() -> None:
    be = ScriptedBackend(
        [
            turn(
                tc("read_inbox"),
                tc("set_prices", SET_PRICES),
                reasoning="look first",
            ),
            turn(tc("end_day")),
            turn(tc("end_day")),
            turn(tc("end_day")),
        ]
    )
    lines: list[str] = []
    agent = LLMAgent(be)
    writer = TrajectoryWriter(None)
    env = short_env()
    result = agent.run_episode(
        env, 0, writer=writer, progress=lines.append, compute_baselines=False
    )
    recs = writer.records

    assert env.sim.done
    assert recs[0]["type"] == "meta"
    assert recs[0]["backend"] == "scripted" and recs[0]["model"] == "scripted"
    assert recs[0]["scenario"] == "goa_boutique_offseason" and recs[0]["seed"] == 0
    steps = [r for r in recs if r["type"] == "step"]
    assert [s["tool"] for s in steps] == [
        "read_inbox",
        "set_prices",
        "end_day",
        "end_day",
        "end_day",
    ]
    assert steps[0]["reasoning"] == "look first" and steps[0]["usage"] == {"completion_tokens": 3}
    assert steps[1]["args"] == json.loads(SET_PRICES)
    assert all(len(s["obs_text"]) <= 2000 for s in steps)
    assert {"latency_s", "content", "invalid", "obs_kind", "reward"} <= set(steps[0])
    assert len([r for r in recs if r["type"] == "day_end"]) == 3
    end = recs[-1]
    assert end["type"] == "episode_end"
    assert end["raw"] == pytest.approx(result.raw)
    assert end["normalised"] is None and end["baselines"] is None
    assert sum(s["reward"] for s in steps) == pytest.approx(result.raw)
    assert result.policy == "scripted"
    assert result.diagnostics["llm_auto_end_day"] == 0
    assert len(lines) == 3 and lines[0].startswith("day 1/3 profit ") and "₹" in lines[0]
    assert "calls 3" in lines[0]

    # day 0's conversation: system (prompt + facts), then the user memory + briefing
    first = be.calls[0]
    assert first[0]["role"] == "system" and env.hotel_facts_text() in first[0]["content"]
    assert first[1]["role"] == "user" and "Day 0" in first[1]["content"]
    # the second call sees the assistant turn and both tool results
    second = be.calls[1]
    assert second[2]["role"] == "assistant"
    assert [t["function"]["name"] for t in second[2]["tool_calls"]] == ["read_inbox", "set_prices"]
    assert [m["tool_call_id"] for m in tool_msgs(second)] == [
        t["id"] for t in second[2]["tool_calls"]
    ]
    # a new day starts a fresh conversation with yesterday's KPI line and change log
    third = be.calls[2]
    assert len(third) == 2
    assert "Night 0 (" in third[1]["content"] and "occupancy" in third[1]["content"]
    assert "Day 0: set_prices" in third[1]["content"]
    days = [r for r in recs if r["type"] == "day_end"]
    assert days[0]["notes"] == [] and days[0]["plan"] == ""


def test_runner_handles_bad_json_and_unknown_tool() -> None:
    be = ScriptedBackend(
        [
            turn(tc("set_prices", '{"changes": [{"from_night": 0, bar'), tc("fly_to_moon")),
            turn(tc("end_day")),
            turn(tc("end_day")),
            turn(tc("end_day")),
        ]
    )
    _, env, recs, result = run(be)
    assert env.sim.done
    assert result.diagnostics["invalid_actions"] == 2
    results = tool_msgs(be.calls[1])
    assert "REJECTED" in results[0]["content"] and "JSON" in results[0]["content"]
    assert "REJECTED" in results[1]["content"] and "fly_to_moon" in results[1]["content"]
    steps = [r for r in recs if r["type"] == "step"]
    assert steps[0]["invalid"] and steps[1]["invalid"]
    assert steps[0]["args"] == '{"changes": [{"from_night": 0, bar'  # kept raw: unparsable


def test_runner_empty_turn_nudge_then_auto_end() -> None:
    be = ScriptedBackend(
        [
            turn(content="I am thinking."),
            turn(),
            turn(tc("end_day")),
            turn(tc("end_day")),
        ]
    )
    agent, env, recs, result = run(be)
    assert env.sim.done
    assert be.calls[1][-1] == {"role": "user", "content": NUDGE}
    assert be.calls[1][-2]["role"] == "assistant" and be.calls[1][-2]["content"] == "I am thinking."
    assert agent.counters["llm_auto_end_day"] == 1
    assert result.diagnostics["llm_auto_end_day"] == 1
    assert len(be.calls) == 4
    ends = [r for r in recs if r["type"] == "step" and r["tool"] == "end_day"]
    assert len(ends) == 3


def test_runner_write_note_persists() -> None:
    be = ScriptedBackend(
        [
            turn(tc("write_note", '{"text": "raise prices on Friday"}'), tc("end_day")),
            turn(tc("write_note", '{"text": "' + "x" * 600 + '"}'), tc("end_day")),
            turn(tc("end_day")),
        ]
    )
    agent, env, _, result = run(be)
    assert tool_msgs(be.calls[1]) == []  # fresh day
    assert "Day 0: raise prices on Friday" in be.calls[1][1]["content"]
    assert agent.memory.notes[-1] == "Day 1: " + "x" * 500
    assert env.tool_calls_total == 3  # write_note never reaches the env
    assert result.diagnostics["invalid_actions"] == 0


def test_runner_memory_reads_cost_no_env_call() -> None:
    be = ScriptedBackend(
        [
            turn(tc("write_note", '{"text": "watch the weekend"}'), tc("end_day")),
            turn(
                tc("read_notes"),
                tc("read_logbook", '{"from_day": 0}'),
                tc("read_logbook", '{"from_day": 7}'),
                tc("end_day"),
            ),
            turn(tc("end_day")),
        ]
    )
    _, env, recs, result = run(be)
    tools = [t["function"]["name"] for t in be.tools[0]]
    assert {"write_note", "read_notes", "read_logbook"} <= set(tools)
    reads = [r for r in recs if r["type"] == "step" and r["tool"] in ("read_notes", "read_logbook")]
    assert "Day 0: watch the weekend" in reads[0]["obs_text"]
    assert "Night 0 results" in reads[1]["obs_text"]
    assert "read_logbook takes" in reads[2]["obs_text"]
    assert [s["invalid"] for s in reads] == [False, False, True]
    assert all(s["reward"] == 0.0 and s["day"] == 1 for s in reads)
    assert env.tool_calls_total == 3  # memory tools never reach the env
    assert result.diagnostics["invalid_actions"] == 0  # the env counted nothing


def test_runner_notes_keep_most_recent() -> None:
    be = ScriptedBackend(
        [
            turn(*[tc("write_note", f'{{"text": "n{i}"}}') for i in range(4)], tc("end_day")),
            turn(tc("end_day")),
            turn(tc("end_day")),
        ]
    )
    agent, *_ = run(be, max_notes=2)
    assert agent.memory.notes == ["Day 0: n2", "Day 0: n3"]
    assert "n1" not in be.calls[1][1]["content"] and "n3" in be.calls[1][1]["content"]


def test_runner_skips_calls_after_end_day() -> None:
    be = ScriptedBackend(
        [
            turn(tc("end_day"), tc("set_prices", SET_PRICES)),
            turn(tc("end_day")),
            turn(tc("end_day")),
        ]
    )
    _, env, recs, _ = run(be)
    steps = [r for r in recs if r["type"] == "step"]
    assert steps[1]["tool"] == "set_prices" and steps[1]["obs_kind"] == "skipped"
    assert steps[1]["obs_text"] == SKIPPED
    assert env.tool_calls_total == 3
    assert len(be.calls[1]) == 2  # the skipped message does not leak into the next day


def test_runner_cap_auto_end_day(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[str, str]] = []
    real = chat_env._tool_message

    def spy(tc: ToolCall, content: str) -> dict:
        sent.append((tc.name, content))
        return real(tc, content)

    monkeypatch.setattr(chat_env, "_tool_message", spy)
    be = ScriptedBackend(
        [
            turn(tc("get_operations"), tc("read_inbox"), tc("get_operations")),
            turn(tc("end_day")),
            turn(tc("end_day")),
        ]
    )
    _, env, recs, result = run(be, env=short_env(cap=2, lookups=0))
    assert env.sim.done
    assert result.diagnostics["auto_end_days"] == 1
    steps = [r for r in recs if r["type"] == "step"]
    assert steps[1]["tool"] == "read_inbox" and steps[1]["obs_kind"] == "briefing"
    assert "Tool-call limit reached" in steps[1]["obs_text"]
    assert steps[2]["obs_kind"] == "skipped"
    assert [r["day"] for r in recs if r["type"] == "day_end"] == [0, 1, 2]
    assert len(be.calls[1]) == 2
    # the capped call's tool message is its own result plus the notice (trajectory: the step)
    assert "Tool-call limit reached" not in steps[0]["obs_text"]
    name, capped = sent[1]
    assert name == "read_inbox"
    assert capped.startswith("Inbox (day 0)")
    assert capped.rstrip().endswith(CAP_PREFIX.strip())
    assert "Day 1" not in capped  # not the next briefing
    assert sent[2] == ("get_operations", SKIPPED)


def test_runner_max_turns_per_day_backstop() -> None:
    notes = [turn(tc("write_note", '{"text": "hmm"}')) for _ in range(3)]
    be = ScriptedBackend([*notes, turn(tc("end_day")), turn(tc("end_day"))])
    agent, env, _, _ = run(be, max_turns_per_day=3)
    assert env.sim.done
    assert agent.counters["llm_auto_end_day"] == 1


class FailingBackend(ScriptedBackend):
    """Raises on the first `fail` calls, then replays its script."""

    def __init__(self, turns: list[AssistantTurn], fail: int) -> None:
        super().__init__(turns)
        self.fail = fail

    def complete(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        if self.fail > 0:
            self.fail -= 1
            raise ConnectionError("server down")
        return super().complete(messages, tools)


def test_runner_retries_backend_errors_then_auto_ends() -> None:
    sleeps: list[float] = []
    be = FailingBackend([turn(tc("end_day")), turn(tc("end_day"))], fail=3)
    agent, env, recs, result = run(be, sleep=sleeps.append)
    assert env.sim.done
    assert sleeps == [5.0, 10.0]
    assert agent.counters["backend_errors"] == 1
    assert result.diagnostics["backend_errors"] == 1
    errs = [r for r in recs if r["type"] == "step" and r["obs_kind"] == "backend_error"]
    assert len(errs) == 1 and "server down" in errs[0]["obs_text"]


def test_runner_retry_recovers() -> None:
    sleeps: list[float] = []
    be = FailingBackend([turn(tc("end_day"))] * 3, fail=1)
    agent, env, _, _ = run(be, sleep=sleeps.append)
    assert env.sim.done and sleeps == [5.0]
    assert agent.counters["backend_errors"] == 0


def test_runner_episode_end_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple] = []

    def fake_score(result, scenario, seed, max_tool_calls_per_day=15):
        seen.append((scenario, seed, max_tool_calls_per_day))
        return {
            "raw": result.raw,
            "normalised": 0.5,
            "normalised_clipped": 0.5,
            "baselines": {"do_nothing": 1.0, "heuristic": 2.0, "oracle": 3.0},
        }

    monkeypatch.setattr(runner.scoring, "score_episode", fake_score)
    monkeypatch.setattr(runner.scoring, "source_matches", lambda source, cfg: True)
    be = ScriptedBackend([turn(tc("end_day"))] * 45)
    writer = TrajectoryWriter(None)
    env = HotelEnv("goa_boutique_offseason", max_tool_calls_per_day=7)  # unmodified: hashes match
    LLMAgent(be).run_episode(env, 0, writer=writer)
    end = writer.records[-1]
    # the run's tool-call cap for the baselines (M6)
    assert seen == [("goa_boutique_offseason", 0, 7)]
    assert end["normalised"] == 0.5 and end["normalised_clipped"] == 0.5
    assert end["baselines"] == {"do_nothing": 1.0, "heuristic": 2.0, "oracle": 3.0}


def test_runner_scoring_failure_still_writes_episode_end(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(result, scenario, seed, max_tool_calls_per_day=15):
        raise FileNotFoundError("unknown scenario: custom")

    monkeypatch.setattr(runner.scoring, "score_episode", boom)
    monkeypatch.setattr(runner.scoring, "source_matches", lambda source, cfg: True)
    writer = TrajectoryWriter(None)
    result = LLMAgent(ScriptedBackend([turn(tc("end_day"))] * 3)).run_episode(
        short_env(), 0, writer=writer, scenario_source="custom.yaml"
    )
    meta, end = writer.records[0], writer.records[-1]
    assert meta["scenario_source"] == "custom.yaml"
    assert end["type"] == "episode_end" and end["raw"] == result.raw
    assert end["normalised"] is None and end["normalised_clipped"] is None
    assert "unknown scenario: custom" in end["score_error"]


# --------------------------------------------------------------------------- dead backend (I2)


class ScheduleBackend(ScriptedBackend):
    """Replays a script whose entries are turns or exceptions to raise."""

    def __init__(self, script: list[AssistantTurn | Exception]) -> None:
        super().__init__([])
        self.script = list(script)

    def complete(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        self.calls.append(messages)
        item = self.script.pop(0) if self.script else ConnectionError("server down")
        if isinstance(item, Exception):
            raise item
        return item


def test_runner_aborts_after_two_failed_days(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_score(*a: object, **k: object) -> dict:
        raise AssertionError("an aborted episode must not be scored")

    monkeypatch.setattr(runner.scoring, "score_episode", no_score)
    env = short_env(horizon=6)
    writer = TrajectoryWriter(None)
    agent = LLMAgent(ScheduleBackend([]), sleep=lambda s: None)
    result = agent.run_episode(env, 0, writer=writer)
    assert env.sim.state.day == runner.MAX_FAILED_DAYS == 2 and not env.sim.done
    assert agent.counters["backend_errors"] == 2
    end = writer.records[-1]
    assert end["type"] == "episode_end" and end["aborted"] is True
    assert "backend" in end["abort_reason"]
    for k in ("raw", "normalised", "normalised_clipped", "baselines", "terminal_value"):
        assert end[k] is None, k
    assert end["raw_so_far"] == pytest.approx(result.raw)
    assert result.diagnostics["aborted"] is True


def test_runner_failed_days_must_be_consecutive_to_abort() -> None:
    err = ConnectionError("blip")
    script: list[AssistantTurn | Exception] = [err, err, err, turn(tc("end_day")), err, err, err]
    writer = TrajectoryWriter(None)
    agent = LLMAgent(ScheduleBackend(script), sleep=lambda s: None)
    env = short_env(horizon=3)
    result = agent.run_episode(env, 0, writer=writer, compute_baselines=False)
    assert env.sim.done and agent.counters["backend_errors"] == 2
    end = writer.records[-1]
    assert "aborted" not in end and end["raw"] == result.raw
    assert result.diagnostics.get("aborted") is not True


def test_runner_refuses_to_score_a_modified_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """A config that differs from its scenario source must not be scored against the source's
    baselines: `score_error` is set instead (deferred T10 minor)."""

    def no_score(*a: object, **k: object) -> dict:
        raise AssertionError("must not score against the wrong baselines")

    monkeypatch.setattr(runner.scoring, "score_episode", no_score)
    monkeypatch.setattr(runner.scoring, "source_matches", lambda source, cfg: False)
    writer = TrajectoryWriter(None)
    env = short_env()  # goa_boutique_offseason with horizon 3, still named goa_boutique_offseason
    LLMAgent(ScriptedBackend([turn(tc("end_day"))] * 3)).run_episode(env, 0, writer=writer)
    end = writer.records[-1]
    assert end["normalised"] is None and end["baselines"] is None
    assert "does not match" in end["score_error"]


def test_runner_rebuilds_the_facts_every_day(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review P2-5: the facts include current wages (a raise changes them), so the runner must
    rebuild them each morning, like the play harness does."""
    env = short_env(horizon=3)
    monkeypatch.setattr(env, "hotel_facts_text", lambda: f"FACTS for day {env.sim.state.day}")
    be = ScriptedBackend([turn(tc("end_day"))] * 3)
    run(be, env)
    systems = [call[0]["content"] for call in be.calls]
    assert [s.endswith(f"FACTS for day {d}") for d, s in enumerate(systems)] == [True] * 3


def test_runner_plan_slot_persists_and_notes_are_dated() -> None:
    be = ScriptedBackend(
        [
            turn(
                tc("write_note", '{"text": "P1", "slot": "plan"}'),
                tc("write_note", '{"text": "n0"}'),
                tc("end_day"),
            ),
            turn(tc("write_note", '{"text": "n1", "slot": "note"}'), tc("end_day")),
            turn(tc("write_note", '{"text": "P2", "slot": "plan"}'), tc("end_day")),
        ]
    )
    agent, _, recs, _ = run(be)
    day2 = be.calls[2][1]["content"]
    assert "Day 0: P1" in day2 and "Day 0: n0" in day2 and "Day 1: n1" in day2
    assert agent.memory.plan == "Day 2: P2"
    assert agent.memory.notes == ["Day 0: n0", "Day 1: n1"]
    ends = [r for r in recs if r["type"] == "day_end"]
    assert [e["plan"] for e in ends] == ["Day 0: P1", "Day 0: P1", "Day 2: P2"]
    assert ends[1]["notes"] == ["Day 0: n0", "Day 1: n1"]
    plan_step = next(r for r in recs if r["type"] == "step" and r["tool"] == "write_note")
    assert plan_step["args"] == {"text": "P1", "slot": "plan"}
    assert plan_step["obs_text"] == "Plan saved."


def test_runner_bad_note_slot_is_invalid() -> None:
    be = ScriptedBackend(
        [turn(tc("write_note", '{"text": "x", "slot": "diary"}'), tc("end_day"))]
        + [turn(tc("end_day"))] * 2
    )
    agent, _, recs, _ = run(be)
    step = next(r for r in recs if r["type"] == "step" and r["tool"] == "write_note")
    assert step["invalid"] and step["obs_kind"] == "error"
    assert agent.memory.notes == [] and agent.memory.plan == ""
