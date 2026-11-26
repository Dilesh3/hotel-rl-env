"""Chat backends: reasoning extraction, Anthropic conversion. No network calls."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from hotel_rl_env.chat.text_calls import split_think
from hotel_rl_env.chat.types import AssistantTurn, ToolCall
from hotel_rl_env.llm.anthropic_backend import AnthropicBackend
from hotel_rl_env.llm.openai_backend import OpenAICompatBackend
from hotel_rl_env.llm.scripted import ScriptedBackend

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "set_price",
            "description": "Set a price.",
            "parameters": {"type": "object", "properties": {"price": {"type": "number"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "end_day",
            "description": "End the day.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


# --------------------------------------------------------------------------- split_think


def test_split_think() -> None:
    assert split_think("<think>plan A</think>\nHello") == ("Hello", "plan A")
    assert split_think("<think>still thinking") == ("", "still thinking")
    assert split_think("just text") == ("just text", "")
    assert split_think(None) == ("", "")
    assert split_think("") == ("", "")
    # an orphan closing tag: everything before it is reasoning
    assert split_think("thought here</think>answer") == ("answer", "thought here")


# --------------------------------------------------------------------------- OpenAI-compatible


class FakeOpenAIClient:
    def __init__(self, message: SimpleNamespace) -> None:
        self.kwargs: list[dict] = []
        self._message = message
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: object) -> SimpleNamespace:
        self.kwargs.append(kwargs)
        usage = SimpleNamespace(model_dump=lambda: {"prompt_tokens": 10, "completion_tokens": 5})
        return SimpleNamespace(choices=[SimpleNamespace(message=self._message)], usage=usage)


def _tool_call(id_: str, name: str, args: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=id_, type="function", function=SimpleNamespace(name=name, arguments=args)
    )


def test_openai_backend_parses_reasoning_field() -> None:
    msg = SimpleNamespace(
        content="",
        reasoning="I should raise prices.",
        tool_calls=[
            _tool_call("c1", "set_price", '{"price": 120}'),
            _tool_call("c2", "end_day", ""),
        ],
    )
    client = FakeOpenAIClient(msg)
    be = OpenAICompatBackend(model="test-model", client=client)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "", "_raw": {"x": 1}},
        {"role": "user", "content": "hi"},
    ]
    turn = be.complete(messages, TOOLS)
    assert turn.reasoning == "I should raise prices."
    assert turn.content == ""
    assert turn.tool_calls == [
        ToolCall("c1", "set_price", '{"price": 120}'),
        ToolCall("c2", "end_day", ""),
    ]
    assert turn.usage == {"prompt_tokens": 10, "completion_tokens": 5}
    sent = client.kwargs[0]
    assert sent["model"] == "test-model"
    assert sent["tools"] == TOOLS
    assert sent["max_tokens"] == 8192
    assert sent["temperature"] == 0.6
    assert "reasoning_effort" not in sent
    assert all(not k.startswith("_") for m in sent["messages"] for k in m)  # private keys stripped
    assert messages[1]["_raw"] == {"x": 1}  # the caller's messages are not mutated


def test_openai_backend_reasoning_in_model_extra() -> None:
    msg = SimpleNamespace(
        content=None, tool_calls=None, model_extra={"reasoning_content": "hidden thoughts"}
    )
    turn = OpenAICompatBackend(model="test-model", client=FakeOpenAIClient(msg)).complete([], TOOLS)
    assert turn.reasoning == "hidden thoughts"
    assert turn.content == ""
    assert turn.tool_calls == []


def test_openai_backend_think_in_content() -> None:
    msg = SimpleNamespace(
        content="<think>check the inbox first</think>Done.",
        tool_calls=[_tool_call("c1", "read_inbox", "{}")],
    )
    turn = OpenAICompatBackend(model="test-model", client=FakeOpenAIClient(msg)).complete([], TOOLS)
    assert turn.content == "Done."
    assert turn.reasoning == "check the inbox first"
    assert turn.tool_calls[0].name == "read_inbox"


# --------------------------------------------------------------------------- Anthropic


class FakeAnthropicClient:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.kwargs: list[dict] = []
        self._responses = list(responses)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: object) -> SimpleNamespace:
        self.kwargs.append(json.loads(json.dumps(kwargs)))  # a deep copy at call time
        return self._responses.pop(0)


class Block(SimpleNamespace):
    def model_dump(self, **_: object) -> dict:
        return dict(vars(self))


def _response(*blocks: Block) -> SimpleNamespace:
    usage = SimpleNamespace(model_dump=lambda **_: {"input_tokens": 100, "output_tokens": 20})
    return SimpleNamespace(content=list(blocks), usage=usage, stop_reason="tool_use")


def test_openai_client_no_sdk_retries_and_long_timeout() -> None:
    """The runner owns retries; the default timeout covers a long reasoning turn."""
    be = OpenAICompatBackend(model="test-model")
    assert be.timeout == 600
    client = be.client  # constructing the SDK client makes no network call
    assert client.max_retries == 0
    assert client.timeout == 600


def test_openai_extra_body_passthrough() -> None:
    msg = SimpleNamespace(content="", tool_calls=[], reasoning=None)
    fake = FakeOpenAIClient(msg)
    OpenAICompatBackend(model="test-model", client=fake).complete([], TOOLS)
    assert "extra_body" not in fake.kwargs[0]
    body = {"top_k": 20}
    OpenAICompatBackend(model="test-model", client=fake, extra_body=body).complete([], TOOLS)
    assert fake.kwargs[1]["extra_body"] == body


def test_anthropic_message_conversion() -> None:
    resp = _response(
        Block(type="thinking", thinking="raise the price", signature="sig1"),
        Block(type="text", text="Raising."),
        Block(type="tool_use", id="tu1", name="set_price", input={"price": 130}),
    )
    client = FakeAnthropicClient([resp])
    be = AnthropicBackend(client=client)
    messages = [
        {"role": "system", "content": "You are the GM."},
        {"role": "user", "content": "Day 0 briefing"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "a",
                    "type": "function",
                    "function": {"name": "read_inbox", "arguments": "{}"},
                },
                {
                    "id": "b",
                    "type": "function",
                    "function": {"name": "set_price", "arguments": '{"price": 100}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "Inbox empty."},
        {"role": "tool", "tool_call_id": "b", "content": "Price set."},
    ]
    turn = be.complete(messages, TOOLS)

    sent = client.kwargs[0]
    assert sent["model"] == "claude-opus-5-5"
    assert sent["max_tokens"] == 16000
    assert sent["system"] == "You are the GM."
    assert sent["output_config"] == {"effort": "medium"}
    assert sent["betas"] == ["server-side-fallback-2026-07-01"]
    assert sent["fallbacks"] == "default"
    assert "temperature" not in sent and "thinking" not in sent
    assert sent["tools"] == [
        {
            "name": "set_price",
            "description": "Set a price.",
            "input_schema": {"type": "object", "properties": {"price": {"type": "number"}}},
        },
        {
            "name": "end_day",
            "description": "End the day.",
            "input_schema": {"type": "object", "properties": {}},
        },
    ]
    assert sent["messages"] == [
        {"role": "user", "content": "Day 0 briefing"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "a", "name": "read_inbox", "input": {}},
                {"type": "tool_use", "id": "b", "name": "set_price", "input": {"price": 100}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": "Inbox empty."},
                {"type": "tool_result", "tool_use_id": "b", "content": "Price set."},
            ],
        },
    ]

    assert turn.content == "Raising."
    assert turn.reasoning == "raise the price"
    assert turn.tool_calls == [ToolCall("tu1", "set_price", json.dumps({"price": 130}))]
    assert turn.usage == {"input_tokens": 100, "output_tokens": 20}


def test_anthropic_replays_thinking_blocks() -> None:
    first = _response(
        Block(type="thinking", thinking="", signature="sigX"),
        Block(type="tool_use", id="tu1", name="end_day", input={}),
    )
    second = _response(Block(type="text", text="ok"))
    client = FakeAnthropicClient([first, second])
    be = AnthropicBackend(client=client)
    messages: list[dict] = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    turn = be.complete(messages, TOOLS)
    assert turn.reasoning == ""
    messages.append(
        {
            "role": "assistant",
            "content": turn.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in turn.tool_calls
            ],
            "_raw": turn.raw,
        }
    )
    messages.append({"role": "tool", "tool_call_id": "tu1", "content": "Day 1 briefing"})
    be.complete(messages, TOOLS)
    sent = client.kwargs[1]["messages"]
    assert sent[1] == {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sigX"},
            {"type": "tool_use", "id": "tu1", "name": "end_day", "input": {}},
        ],
    }
    assert sent[2] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "Day 1 briefing"}],
    }


def test_anthropic_echo_keeps_a_turn_without_fallback_as_it_came() -> None:
    """With no fallback block, a recorded turn is sent back exactly as it came: thinking, text
    and tool_use in order, nothing repeated (a text block used to be prepended again)."""
    first = _response(
        Block(type="thinking", thinking="", signature="sigX"),
        Block(type="text", text="Raising the weekend BAR."),
        Block(type="tool_use", id="tu1", name="end_day", input={}),
    )
    client = FakeAnthropicClient([first, _response(Block(type="text", text="ok"))])
    be = AnthropicBackend(client=client)
    messages: list[dict] = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    turn = be.complete(messages, TOOLS)
    messages.append(
        {
            "role": "assistant",
            "content": turn.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in turn.tool_calls
            ],
            "_raw": turn.raw,
        }
    )
    messages.append({"role": "tool", "tool_call_id": "tu1", "content": "Day 1 briefing"})
    be.complete(messages, TOOLS)
    assert client.kwargs[1]["messages"][1]["content"] == [
        {"type": "thinking", "thinking": "", "signature": "sigX"},
        {"type": "text", "text": "Raising the weekend BAR."},
        {"type": "tool_use", "id": "tu1", "name": "end_day", "input": {}},
    ]


def test_anthropic_client_is_lazy() -> None:
    be = AnthropicBackend()  # must not need credentials or network at construction
    assert be._client is None


# --------------------------------------------------------------------------- scripted


def test_scripted_backend_records_and_exhausts() -> None:
    t = AssistantTurn(content="", reasoning="", tool_calls=[], usage={}, raw={})
    be = ScriptedBackend([t])
    msgs = [{"role": "user", "content": "x"}]
    assert be.complete(msgs, TOOLS) is t
    msgs.append({"role": "user", "content": "y"})
    assert be.calls == [[{"role": "user", "content": "x"}]]  # a snapshot, not a reference
    with pytest.raises(IndexError):
        be.complete(msgs, TOOLS)


def test_anthropic_client_disables_sdk_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    import anthropic

    seen: dict = {}

    class FakeAnthropic:
        def __init__(self, **kwargs: object) -> None:
            seen.update(kwargs)

    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    be = AnthropicBackend()
    assert isinstance(be.client, FakeAnthropic)
    assert seen.get("max_retries") == 0  # the runner owns retries


def test_anthropic_replay_of_empty_content_is_not_an_empty_message() -> None:
    from hotel_rl_env.llm.anthropic_backend import anthropic_messages

    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "_raw": {"provider": "anthropic", "content": []}},
        {"role": "user", "content": "again"},
    ]
    _, out = anthropic_messages(msgs)
    assert out[1]["role"] == "assistant" and out[1]["content"]


# --------------------------------------------------------------------------- fallbacks, refusals


def _sdk_blocks(*dicts: dict) -> list:
    """Real SDK content blocks, so `model_dump` behaves as it does on a live response."""
    from anthropic.types.beta import BetaContentBlock
    from pydantic import TypeAdapter

    adapter = TypeAdapter(BetaContentBlock)
    return [adapter.validate_python(d) for d in dicts]


FALLBACK = {
    "type": "fallback",
    "from": {"model": "claude-opus-5-5"},
    "to": {"model": "claude-opus-4-8"},
    "trigger": {"type": "refusal"},
}


def test_anthropic_fallback_block_replays_by_alias() -> None:
    """The SDK names the field `from_`; the API only accepts `from`, so the raw block must be
    dumped by alias or the next turn of the day is a 400."""
    blocks = _sdk_blocks(
        FALLBACK, {"type": "tool_use", "id": "tu1", "name": "end_day", "input": {}}
    )
    resp = SimpleNamespace(content=blocks, usage=None, stop_reason="tool_use")
    turn = AnthropicBackend(client=FakeAnthropicClient([resp])).complete([], TOOLS)
    assert turn.raw["content"][0] == FALLBACK
    assert turn.tool_calls == [ToolCall("tu1", "end_day", "{}")]


def test_anthropic_echo_omits_declined_blocks_before_the_last_fallback() -> None:
    """API rule for echoing a mid-output fallback: thinking, redacted_thinking and tool_use blocks
    before the final `fallback` block are omitted; text and the boundary itself stay in place;
    everything after it echoes unchanged. A declined call is never run either."""
    from hotel_rl_env.llm.anthropic_backend import anthropic_messages

    declined = [
        {"type": "thinking", "thinking": "", "signature": "s1"},
        {"type": "text", "text": "Checking."},
        {"type": "redacted_thinking", "data": "xx"},
        {"type": "tool_use", "id": "tu0", "name": "set_price", "input": {"price": 1}},
    ]
    served = [
        {"type": "thinking", "thinking": "", "signature": "s2"},
        {"type": "tool_use", "id": "tu1", "name": "end_day", "input": {}},
    ]
    resp = SimpleNamespace(
        content=_sdk_blocks(*declined, FALLBACK, *served), usage=None, stop_reason="tool_use"
    )
    turn = AnthropicBackend(client=FakeAnthropicClient([resp])).complete([], TOOLS)
    assert [tc.id for tc in turn.tool_calls] == ["tu1"]
    msgs = [
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "", "_raw": turn.raw},
        {"role": "tool", "tool_call_id": "tu1", "content": "Day ended."},
    ]
    _, out = anthropic_messages(msgs)
    assert out[1]["content"] == [{"type": "text", "text": "Checking."}, FALLBACK, *served]


def test_anthropic_refusal_is_a_backend_error() -> None:
    """A refusal (the whole fallback chain declined) is raised, so the runner retries it and
    records it as a backend error instead of an empty turn."""
    from hotel_rl_env.llm.anthropic_backend import ModelRefusal

    details = SimpleNamespace(category="general_harms", explanation="declined")
    resp = SimpleNamespace(content=[], usage=None, stop_reason="refusal", stop_details=details)
    with pytest.raises(ModelRefusal, match="general_harms"):
        AnthropicBackend(client=FakeAnthropicClient([resp])).complete([], TOOLS)
