"""Text tool-call fallback for small models. No network calls."""

from __future__ import annotations

import json
from types import SimpleNamespace

from hotel_rl_env.chat.text_calls import parse_text_tool_calls
from hotel_rl_env.chat.types import AssistantTurn, ToolCall
from hotel_rl_env.config import load_scenario
from hotel_rl_env.env import HotelEnv
from hotel_rl_env.llm.openai_backend import OpenAICompatBackend
from hotel_rl_env.llm.runner import LLMAgent
from hotel_rl_env.llm.scripted import ScriptedBackend
from hotel_rl_env.trajectory import TrajectoryWriter

KNOWN = {"get_forecast", "get_reservations", "get_staff", "end_day", "set_price"}
TOOLS = [{"type": "function", "function": {"name": n, "parameters": {}}} for n in sorted(KNOWN)]


def short_env() -> HotelEnv:
    cfg = load_scenario("goa_boutique_offseason").model_copy(update={"horizon_days": 3})
    return HotelEnv(cfg, max_tool_calls_per_day=15)


def _pairs(calls: list[ToolCall]) -> list[tuple[str, dict]]:
    return [(c.name, json.loads(c.arguments)) for c in calls]


def test_parse_json_object() -> None:
    calls = parse_text_tool_calls('{"name": "get_forecast", "arguments": {"days": 3}}', KNOWN)
    assert _pairs(calls) == [("get_forecast", {"days": 3})]
    assert calls[0].id == "text_call_0"
    calls = parse_text_tool_calls('{"name": "get_reservations", "arguments": {}}', KNOWN)
    assert _pairs(calls) == [("get_reservations", {})]
    s = parse_text_tool_calls('{"name": "get_forecast", "parameters": "{\\"days\\": 2}"}', KNOWN)
    assert _pairs(s) == [("get_forecast", {"days": 2})]


def test_parse_tool_call_tags() -> None:
    text = '<tool_call>\n{"name": "end_day", "arguments": {}}\n</tool_call>'
    assert _pairs(parse_text_tool_calls(text, KNOWN)) == [("end_day", {})]


def test_parse_python_call_syntax() -> None:
    calls = parse_text_tool_calls("get_forecast(days=1)\nget_staff()", KNOWN)
    assert _pairs(calls) == [("get_forecast", {"days": 1}), ("get_staff", {})]
    assert [c.id for c in calls] == ["text_call_0", "text_call_1"]
    bullet = parse_text_tool_calls("- `set_price(price=99.5, room_type='standard')`", KNOWN)
    assert _pairs(bullet) == [("set_price", {"price": 99.5, "room_type": "standard"})]
    pos = parse_text_tool_calls("get_forecast(3, days=2)", KNOWN)
    assert _pairs(pos) == [("get_forecast", {"days": 2})]


def test_parse_ignores_unknown_and_malformed() -> None:
    prose = (
        "The user has requested assistance in generating code for a specific task, "
        "but the context provided indicates a simulation"
    )
    assert parse_text_tool_calls(prose, KNOWN) == []
    assert parse_text_tool_calls('{"name": "launch_missiles", "arguments": {}}', KNOWN) == []
    assert parse_text_tool_calls('{"name": "get_forecast", "arguments": {"days": ', KNOWN) == []
    assert parse_text_tool_calls("<tool_call>not json</tool_call>", KNOWN) == []
    assert parse_text_tool_calls("get_forecast(days=__import__('os'))", KNOWN) == []
    assert parse_text_tool_calls("get_forecast(days=", KNOWN) == []
    assert parse_text_tool_calls("", KNOWN) == []


def test_parse_json_array_and_fence() -> None:
    text = (
        "Plan:\n```json\n"
        '[{"name": "get_forecast", "arguments": {"days": 2}},'
        ' {"name": "end_day", "arguments": {}}]\n```'
    )
    assert _pairs(parse_text_tool_calls(text, KNOWN)) == [
        ("get_forecast", {"days": 2}),
        ("end_day", {}),
    ]


def test_ids_unique_per_backend_instance() -> None:
    msg = SimpleNamespace(content='{"name": "end_day", "arguments": {}}', tool_calls=None)
    be = OpenAICompatBackend(model="test-model", client=_Client(msg))
    a = be.complete([], TOOLS).tool_calls[0].id
    b = be.complete([], TOOLS).tool_calls[0].id
    assert a != b


class _Client:
    def __init__(self, message: SimpleNamespace) -> None:
        self._message = message
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(choices=[SimpleNamespace(message=self._message)], usage=None)


def test_backend_uses_text_fallback_when_no_tool_calls() -> None:
    msg = SimpleNamespace(
        content="<think>maybe get_staff()</think>get_forecast(days=1)\nget_staff()",
        tool_calls=None,
    )
    turn = OpenAICompatBackend(model="test-model", client=_Client(msg)).complete([], TOOLS)
    assert _pairs(turn.tool_calls) == [("get_forecast", {"days": 1}), ("get_staff", {})]
    assert turn.raw["text_tool_calls"] is True
    assert turn.content == "get_forecast(days=1)\nget_staff()"


def test_backend_ignores_calls_in_reasoning_only() -> None:
    msg = SimpleNamespace(content="<think>I could call get_staff()</think>ok", tool_calls=None)
    turn = OpenAICompatBackend(model="test-model", client=_Client(msg)).complete([], TOOLS)
    assert turn.tool_calls == []
    assert "text_tool_calls" not in turn.raw


def test_backend_prefers_real_tool_calls() -> None:
    tc = SimpleNamespace(id="c1", function=SimpleNamespace(name="end_day", arguments="{}"))
    msg = SimpleNamespace(content="get_staff()", tool_calls=[tc])
    turn = OpenAICompatBackend(model="test-model", client=_Client(msg)).complete([], TOOLS)
    assert [c.name for c in turn.tool_calls] == ["end_day"]
    assert not turn.raw.get("text_tool_calls")


def test_runner_counts_and_records_text_parsed() -> None:
    def t(calls: list[ToolCall], raw: dict) -> AssistantTurn:
        return AssistantTurn(content="", reasoning="", tool_calls=calls, raw=raw)

    be = ScriptedBackend(
        [
            t([ToolCall("a", "read_inbox", "{}")], {"text_tool_calls": True}),
            t([ToolCall("b", "end_day", "{}")], {}),
            t([ToolCall("c", "end_day", "{}")], {}),
            t([ToolCall("d", "end_day", "{}")], {}),
        ]
    )
    agent = LLMAgent(be)
    writer = TrajectoryWriter(None)
    agent.run_episode(short_env(), 0, writer=writer, compute_baselines=False)
    steps = [r for r in writer.records if r["type"] == "step"]
    assert agent.counters["text_tool_calls"] == 1
    assert steps[0]["text_parsed"] is True
    assert all("text_parsed" not in s for s in steps[1:])


def test_unhashable_name_and_non_json_literals_do_not_raise() -> None:
    assert parse_text_tool_calls('{"name": ["x"], "arguments": {}}', KNOWN) == []
    assert parse_text_tool_calls("get_forecast(days={1, 2})", KNOWN) == []
    assert parse_text_tool_calls('get_forecast(days=b"x")', KNOWN) == []
    ok = parse_text_tool_calls("get_forecast(days={1, 2})\nget_staff()", KNOWN)
    assert [c.name for c in ok] == ["get_staff"]


def test_json_must_be_line_anchored() -> None:
    mid = 'Example: {"name":"end_day","arguments":{}}'
    assert parse_text_tool_calls(mid, KNOWN) == []
    fenced = 'Plan:\n```json\n{"name": "end_day", "arguments": {}}\n```'
    assert _pairs(parse_text_tool_calls(fenced, KNOWN)) == [("end_day", {})]
    tagged = '<tool_call>{"name": "end_day", "arguments": {}}</tool_call>'
    assert _pairs(parse_text_tool_calls(tagged, KNOWN)) == [("end_day", {})]
    one = parse_text_tool_calls("1. get_forecast(days=3)", KNOWN)
    assert _pairs(one) == [("get_forecast", {"days": 3})]
    tag_py = parse_text_tool_calls("<tool_call>get_staff()</tool_call>", KNOWN)
    assert _pairs(tag_py) == [("get_staff", {})]


def test_rejected_outer_object_interior_not_rescanned() -> None:
    text = '{"note": 1, "inner": {"name": "end_day", "arguments": {}}}'
    assert parse_text_tool_calls(text, KNOWN) == []
    multi = '{\n  "inner": {\n  "name": "end_day", "arguments": {}\n  }\n}'
    assert parse_text_tool_calls(multi, KNOWN) == []


def test_text_calls_accept_the_tool_args_shape() -> None:
    """The env's own examples teach {"tool": ..., "args": {...}}; a model that copies them in text
    is understood."""
    text = '{"tool": "set_marketing_budget", "args": {"daily_amount": 1000}}'
    calls = parse_text_tool_calls(text, {"set_marketing_budget"})
    assert [(c.name, json.loads(c.arguments)) for c in calls] == [
        ("set_marketing_budget", {"daily_amount": 1000})
    ]
