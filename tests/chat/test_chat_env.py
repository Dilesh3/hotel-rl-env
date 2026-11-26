"""HotelChatEnv: the day protocol a trainer (or the runner) drives one assistant turn at a time."""

from __future__ import annotations

import json
import math
import pathlib

import pytest

from hotel_rl_env.chat.chat_env import NUDGE, SKIPPED, HotelChatEnv
from hotel_rl_env.chat.context import build_day_messages
from hotel_rl_env.chat.memory import MAX_NOTES_PER_DAY, MEMORY_TOOLS
from hotel_rl_env.chat.types import AssistantTurn, ToolCall
from hotel_rl_env.config import SIM_VERSION, config_hash
from hotel_rl_env.env import HotelEnv

SCEN = "goa_boutique_offseason"


def _msg(*calls: tuple[str, object], content: str = "") -> dict:
    """An OpenAI-shaped assistant message with these tool calls."""
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": f"c{i}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            for i, (name, args) in enumerate(calls)
        ],
    }


def _turn(*calls: tuple[str, object]) -> AssistantTurn:
    return AssistantTurn(
        "", "", [ToolCall(f"c{i}", n, json.dumps(a)) for i, (n, a) in enumerate(calls)]
    )


@pytest.fixture
def chat() -> HotelChatEnv:
    c = HotelChatEnv(SCEN)
    c.reset(0)
    return c


def test_reset_returns_the_runners_day_messages() -> None:
    chat = HotelChatEnv(SCEN)
    msgs = chat.reset(0)
    env = HotelEnv(SCEN)
    env.reset(0)
    assert msgs == build_day_messages(env, [], "") == chat.messages
    names = [t["function"]["name"] for t in chat.tools]
    assert names[-3:] == list(MEMORY_TOOLS) and "end_day" in names


def test_end_day_starts_a_fresh_day(chat: HotelChatEnv) -> None:
    step = chat.step(_msg(("get_operations", {}), ("end_day", {})))
    assert step.day_ended and not step.done and chat.env.sim.state.day == 1
    assert step.reward != 0.0
    assert [m["role"] for m in step.messages] == ["system", "user"]
    assert step.messages == chat.messages and step.messages is not chat.messages  # a snapshot
    assert step.ended_messages is not None
    assert [m["role"] for m in step.ended_messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert [m["content"][:20] for m in step.tool_messages] == [
        m["content"][:20] for m in step.ended_messages[-2:]
    ]


def test_calls_after_the_day_ended_are_skipped(chat: HotelChatEnv) -> None:
    step = chat.step(_msg(("end_day", {}), ("read_inbox", {})))
    assert step.tool_messages[1]["content"] == SKIPPED
    assert chat.counters["skipped_calls"] == 1 and chat.env.lookups_today == 0


def test_empty_turn_nudges_then_ends_the_day(chat: HotelChatEnv) -> None:
    first = chat.step({"role": "assistant", "content": "Let me think."})
    assert not first.day_ended and chat.messages[-1] == {"role": "user", "content": NUDGE}
    second = chat.step({"role": "assistant", "content": "Still thinking."})
    assert second.day_ended and chat.counters["llm_auto_end_day"] == 1
    assert chat.env.sim.state.day == 1


def test_turn_backstop_ends_the_day() -> None:
    chat = HotelChatEnv(SCEN, max_turns_per_day=2)
    chat.reset(0)
    assert not chat.step(_msg(("read_inbox", {}))).day_ended
    assert chat.step(_msg(("read_inbox", {}))).day_ended
    assert chat.counters["llm_auto_end_day"] == 1


def test_memory_tools_never_step_the_env(chat: HotelChatEnv) -> None:
    step = chat.step(
        _msg(
            ("write_note", {"text": "watch the weekend"}),
            ("read_notes", {}),
            ("read_logbook", {"from_day": 0}),
        )
    )
    assert not step.day_ended
    assert chat.env.tool_calls_today == 0 and chat.env.lookups_today == 0
    assert chat.env.decision_log == []
    assert "watch the weekend" in step.tool_messages[1]["content"]
    assert chat.memory.notes == ["Day 0: watch the weekend"]


def test_a_dict_a_turn_and_text_calls_run_the_same_calls() -> None:
    calls = (("set_marketing_budget", {"daily_amount": 4000}), ("get_operations", {}))
    text = "\n".join(
        "<tool_call>" + json.dumps({"name": n, "arguments": a}) + "</tool_call>" for n, a in calls
    )
    outs = []
    for turn in (_turn(*calls), _msg(*calls), {"role": "assistant", "content": text}, text):
        chat = HotelChatEnv(SCEN)
        chat.reset(0)
        step = chat.step(turn)
        outs.append(([m["content"] for m in step.tool_messages], chat.env.decision_log))
    assert all(o == outs[0] for o in outs)
    assert len(outs[0][0]) == 2


def test_rewards_sum_to_the_raw_score() -> None:
    chat = HotelChatEnv(SCEN)
    chat.reset(1)
    step = chat.step(_msg(("end_day", {})))
    total = step.reward
    while not step.done:
        step = chat.step(_msg(("end_day", {})))
        total += step.reward
    assert step.ended_messages is not None and step.messages == []
    assert total == pytest.approx(chat.score()["raw"])


def test_stepping_a_finished_season_raises() -> None:
    chat = HotelChatEnv(SCEN)
    chat.reset(1)
    while not chat.step(_msg(("end_day", {}))).done:
        pass
    with pytest.raises(RuntimeError):
        chat.step(_msg(("end_day", {})))


def test_clone_is_independent(chat: HotelChatEnv) -> None:
    chat.step(_msg(("write_note", {"text": "base"}), ("end_day", {})))
    twin, other = chat.clone(), chat.clone()
    other.step(
        _msg(("write_note", {"text": "other"}), ("set_marketing_budget", {"daily_amount": 1}))
    )
    assert chat.memory.notes == ["Day 0: base"] and chat.env.decision_log == []
    assert chat.env.tool_calls_today == 0 and len(chat.messages) == 2
    a = [chat.step(_msg(("end_day", {}))).reward for _ in range(3)]
    b = [twin.step(_msg(("end_day", {}))).reward for _ in range(3)]
    assert a == b


def test_call_runs_one_tool(chat: HotelChatEnv) -> None:
    res = chat.call("set_marketing_budget", {"daily_amount": 2500})
    assert res.kind == "tool_result" and not res.invalid and not res.day_ended
    assert res.records[0]["tool"] == "set_marketing_budget"
    bad = chat.call("read_notes", None)  # no arguments reads like {}
    assert not bad.invalid and "Your plan:" in bad.text
    end = chat.call("end_day")
    assert end.day_ended and end.records[-1]["type"] == "day_end"
    assert chat.messages[1]["content"].startswith("Your plan:")  # a fresh morning


def test_normalised_return_is_the_normalised_score() -> None:
    from hotel_rl_env.episode import EpisodeResult
    from hotel_rl_env.scoring import score_episode

    chat = HotelChatEnv(SCEN, reward="normalised")
    chat.reset(2)
    first = chat.step(_msg(("set_marketing_budget", {"daily_amount": 6000}), ("end_day", {})))
    total, raw = first.reward, sum(r["reward"] for r in first.records if r["type"] == "step")
    assert first.info["raw_reward"] == pytest.approx(raw)
    while not chat.done:
        step = chat.step(_msg(("end_day", {})))
        total += step.reward
        raw += sum(r["reward"] for r in step.records if r["type"] == "step")
    result = EpisodeResult.from_env(chat.env, "test", SCEN, 2)
    assert total == pytest.approx(score_episode(result, SCEN, 2)["normalised"], abs=1e-9)
    assert raw == pytest.approx(result.raw)  # trajectory records keep the raw rewards


def test_normalised_reward_needs_the_scenario_it_came_from() -> None:
    from hotel_rl_env.config import load_scenario

    cfg = load_scenario(SCEN).model_copy(update={"comp_base": 9999.0})
    with pytest.raises(ValueError, match="scenario_source"):
        HotelChatEnv(cfg, reward="normalised").reset(0)
    with pytest.raises(ValueError, match="reward"):
        HotelChatEnv(SCEN, reward="profit")  # type: ignore[arg-type]


def test_memory_reads_are_limited_per_day(chat: HotelChatEnv) -> None:
    from hotel_rl_env.chat.memory import MAX_MEMORY_READS_PER_DAY

    reads = [("read_notes", {}), ("read_logbook", {"from_day": 0})] * MAX_MEMORY_READS_PER_DAY
    step = chat.step(_msg(*reads[: MAX_MEMORY_READS_PER_DAY + 1]))
    texts = [m["content"] for m in step.tool_messages]
    assert not any("memory reads a day" in t for t in texts[:-1])
    assert f"{MAX_MEMORY_READS_PER_DAY} memory reads a day" in texts[-1]
    assert step.records[-1]["invalid"] and step.info["invalid_calls"] == 1
    assert chat.env.tool_calls_today == 0 and chat.env.lookups_today == 0
    chat.step(_msg(("end_day", {})))
    assert "memory reads" not in chat.step(_msg(("read_notes", {}))).tool_messages[0]["content"]


def test_content_parts_and_a_null_function_are_accepted(chat: HotelChatEnv) -> None:
    call = json.dumps({"name": "set_marketing_budget", "arguments": {"daily_amount": 3000}})
    parts = [
        {"type": "text", "text": "Raising marketing."},
        {"type": "text", "text": f"<tool_call>{call}</tool_call>"},
    ]
    step = chat.step({"role": "assistant", "content": parts})
    assert [r["tool"] for r in step.records] == ["set_marketing_budget"]
    assert not step.records[0]["invalid"]
    bad = chat.step(
        {"role": "assistant", "content": "", "tool_calls": [{"id": "z", "function": None}]}
    )
    assert bad.records[0]["invalid"] and not bad.day_ended


def test_non_string_arguments_never_crash(chat: HotelChatEnv) -> None:
    turn = AssistantTurn(
        "",
        "",
        [
            ToolCall("a", "set_marketing_budget", {"daily_amount": 2000}),  # type: ignore[arg-type]
            ToolCall("b", "end_day", {}),  # type: ignore[arg-type]
            ToolCall("c", "read_inbox", {"x": 1}),  # type: ignore[arg-type]
        ],
    )
    step = chat.step(turn)
    assert step.day_ended and [r["args"] for r in step.records if r["type"] == "step"] == [
        {"daily_amount": 2000},
        {},
        {"x": 1},
    ]


def test_step_info_counts_invalid_calls(chat: HotelChatEnv) -> None:
    step = chat.step(
        _msg(("set_marketing_budget", {"daily": 1}), ("write_note", {}), ("get_operations", {}))
    )
    assert step.info["invalid_calls"] == 2


def test_step_messages_are_a_snapshot(chat: HotelChatEnv) -> None:
    first = chat.step(_msg(("get_operations", {})))
    kept = list(first.messages)
    chat.step(_msg(("read_inbox", {})))
    assert first.messages == kept


@pytest.mark.parametrize(
    "arguments",
    ["null", "[]", "3", '"x"', json.dumps(json.dumps({"from_night": 0, "to_night": 1}))],
)
def test_non_object_arguments_record_as_given_and_replay_invalid(arguments: str) -> None:
    """An invalid call must be recorded in a form that replays as the same invalid call."""
    chat = HotelChatEnv("goa_boutique_offseason")
    chat.reset(0)
    for step_or_call in ("step", "call"):
        if step_or_call == "step":
            turn = AssistantTurn("", "", [ToolCall("c0", "get_forecast", arguments)])
            records = chat.step(turn).records
        else:
            records = chat.call("get_forecast", arguments).records
        rec = records[0]
        assert rec["invalid"] and rec["args"] == arguments
        replay = HotelEnv("goa_boutique_offseason")
        replay.reset(0)
        _, _, _, _, info = replay.step({"tool": rec["tool"], "args": rec["args"]})
        assert info["invalid_action"]


def test_nan_arguments_are_invalid_and_files_stay_standard_json(tmp_path) -> None:
    from hotel_rl_env.trajectory import TrajectoryWriter

    chat = HotelChatEnv("goa_boutique_offseason")
    chat.reset(0)
    nan_call = ToolCall("c0", "set_marketing_budget", '{"daily_amount": NaN}')
    step = chat.step(AssistantTurn("", "", [nan_call]))
    rec = step.records[0]
    assert rec["invalid"] and rec["args"] == '{"daily_amount": NaN}'
    with TrajectoryWriter(tmp_path / "t.jsonl") as w:
        for r in step.records:
            w.write(r)

    def refuse(name: str) -> object:
        raise ValueError(f"non-standard JSON constant {name}")

    for line in (tmp_path / "t.jsonl").read_text().splitlines():
        json.loads(line, parse_constant=refuse)


def test_step_meta_adds_fields_without_crashing(chat: HotelChatEnv) -> None:
    step = chat.step(_turn(("get_operations", {})), meta={"latency_s": 1.5, "sample": 3})
    rec = step.records[0]
    assert rec["latency_s"] == 1.5 and rec["sample"] == 3


@pytest.mark.parametrize("meta", [{"reward": 9.0}, {"tool": "x"}, {"type": "x"}, {"v": math.nan}])
def test_bad_step_meta_is_refused_before_anything_runs(chat: HotelChatEnv, meta: dict) -> None:
    day, messages = chat.day, list(chat.messages)
    with pytest.raises(ValueError):
        chat.step(_turn(("end_day", {})), meta=meta)
    assert chat.day == day and chat.messages == messages and chat.counters["completions"] == 0


def test_meta_record_carries_limits_and_config_hash() -> None:
    chat = HotelChatEnv(SCEN, max_tool_calls_per_day=7, max_lookups_per_day=3, max_notes=2)
    chat.reset(4)
    m = chat.meta_record("m", "b", source="llm")
    assert (m["type"], m["scenario"], m["seed"], m["model"], m["backend"]) == (
        "meta",
        SCEN,
        4,
        "m",
        "b",
    )
    assert m["scenario_source"] == SCEN and m["config_hash"] == config_hash(chat.env.cfg)
    assert (m["max_tool_calls_per_day"], m["max_lookups_per_day"], m["max_notes"]) == (7, 3, 2)
    assert (m["max_empty_turns"], m["max_turns_per_day"]) == (1, 20)
    assert m["source"] == "llm" and m["sim_version"] == SIM_VERSION


def test_notes_written_counts_stored_notes_only(chat: HotelChatEnv) -> None:
    for i in range(MAX_NOTES_PER_DAY + 2):
        chat.call("write_note", {"text": f"note {i}"})
    chat.call("write_note", {"bad": 1})
    assert len(chat.memory.all_notes) == MAX_NOTES_PER_DAY
    assert chat.counters["notes_written"] == MAX_NOTES_PER_DAY


def test_prompt_and_schemas_state_the_configured_limits() -> None:
    chat = HotelChatEnv(SCEN, max_notes=2)
    system = chat.reset(0)[0]["content"]
    assert "the most recent 2 are shown" in system and "most recent 5" not in system
    texts = [json.dumps(t) for t in chat.tools if t["function"]["name"] in MEMORY_TOOLS]
    assert any("the 2 most recent" in t for t in texts)
    assert not any("5 most recent" in t for t in texts)


def _call_msg(call: object, **extra: object) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": call, **extra}


@pytest.mark.parametrize(
    "msg",
    [
        _call_msg([{"id": "a", "function": "get_operations"}]),  # function as a string
        _call_msg(["get_operations"]),  # a call that is not an object
        _call_msg({"id": "a", "function": {"name": "nope", "arguments": "{}"}}),  # not a list
        _call_msg([{"id": "a", "function": {"name": 5, "arguments": "{}"}}]),  # a non-string name
        _call_msg([{"id": 7, "function": {"name": "set_prices", "arguments": {1, 2}}}]),
    ],
)
def test_odd_message_shapes_are_invalid_calls(chat: HotelChatEnv, msg: dict) -> None:
    step = chat.step(msg)
    calls = [r for r in step.records if r["type"] == "step"]
    assert calls and all(r["invalid"] for r in calls)
    json.dumps(step.records, allow_nan=False)  # and every record can be written


def test_odd_usage_is_dropped(chat: HotelChatEnv) -> None:
    msg = _call_msg([{"id": "a", "function": {"name": "get_operations"}}], usage=[1, 2])
    rec = chat.step(msg).records[0]
    assert not rec["invalid"] and rec["usage"] == {}


def test_numpy_arguments_behave_like_python_numbers(chat: HotelChatEnv) -> None:
    """np.int64(1500) is 1500 on every path: a structured tool call in a turn (it was rejected as
    unparsable), a direct call, and the env's decision log behind the change log."""
    import numpy as np

    turn = AssistantTurn(
        "",
        "",
        [ToolCall("a", "set_marketing_budget", {"daily_amount": np.int64(1500)})],  # type: ignore[arg-type]
    )
    rec = chat.step(turn).records[0]
    assert not rec["invalid"] and rec["args"] == {"daily_amount": 1500}
    res = chat.call("set_marketing_budget", {"daily_amount": np.int64(1600)})
    assert not res.invalid and res.records[0]["args"] == {"daily_amount": 1600}
    assert chat.env.decision_log[-1]["args"] == {"daily_amount": 1600}


def test_max_notes_must_be_at_least_one() -> None:
    """max_notes=0 kept every note while the prompt said none are shown (Memory's [-0:] is the
    whole list); it is refused, like the env's other limits."""
    with pytest.raises(ValueError, match="max_notes"):
        HotelChatEnv(SCEN, max_notes=0)


@pytest.mark.parametrize(
    "tool,args",
    [
        ("set_marketing_budget", {"daily_amount": 10**5000}),
        ("get_forecast", {"from_night": 10**5000, "to_night": 3}),
        ("write_note", {"text": "x", "slot": 10**5000}),
        ("read_notes", {"from_day": 10**5000}),
        ("read_logbook", {"from_day": 10**5000}),
    ],
)
def test_an_integer_too_long_to_write_is_an_invalid_call(
    chat: HotelChatEnv, tool: str, args: dict
) -> None:
    """In a turn or a direct call, env and memory tools alike: invalid, never a crash."""
    assert chat.call(tool, args).invalid
    step = chat.step(AssistantTurn("", "", [ToolCall("c0", tool, args)]))  # type: ignore[arg-type]
    assert step.records[0]["invalid"]


def test_write_note_refuses_an_unknown_key(chat: HotelChatEnv) -> None:
    """Like every other tool, write_note refuses a key it does not take: "kind": "plan" saved the
    plan as a dated note, with "Noted."."""
    res = chat.call("write_note", {"text": "Hold BAR at 6,000", "kind": "plan"})
    assert res.invalid and "nothing was saved" in res.text
    assert chat.memory.plan == "" and chat.memory.notes == []


def test_meta_records_a_yaml_path_absolute(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative YAML path is recorded absolute, so score and view work from any directory (run
    stored it as given, unlike play)."""
    from hotel_rl_env.config import _scenario_dir

    (tmp_path / "s.yaml").write_text((_scenario_dir() / f"{SCEN}.yaml").read_text())
    monkeypatch.chdir(tmp_path)
    chat = HotelChatEnv("s.yaml")
    chat.reset(0)
    want = str(tmp_path / "s.yaml")
    assert chat.meta_record("m", "b")["scenario_source"] == want
    assert chat.meta_record("m", "b", scenario_source="s.yaml")["scenario_source"] == want


@pytest.mark.parametrize("field", ["id", "name"])
def test_a_tool_call_id_or_name_too_long_to_write_is_not_a_crash(
    chat: HotelChatEnv, field: str
) -> None:
    """A malformed OpenAI-shaped call (an id or name that is a 5,000-digit integer) is read like
    any other malformed call."""
    call = {"id": "c0", "function": {"name": "read_inbox", "arguments": "{}"}}
    if field == "id":
        call["id"] = 10**5000  # type: ignore[assignment]
    else:
        call["function"]["name"] = 10**5000  # type: ignore[index]
    step = chat.step({"role": "assistant", "content": "", "tool_calls": [call]})
    assert step.records[0]["invalid"] is (field == "name")
