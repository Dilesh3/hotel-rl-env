"""What a model's turn is to the chat env: an assistant turn with its tool calls.

Messages are OpenAI-format dicts (`role` system/user/assistant/tool, with `tool_calls` and
`tool_call_id`). An assistant message may carry the backend's raw payload under the private key
`"_raw"`; `AnthropicBackend` replays it (thinking and tool_use blocks, less a declined model's),
and every backend strips `_`-prefixed keys before sending (`llm.backend.public_messages`).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # the raw JSON string, parsed (and validated) by the environment


@dataclass
class AssistantTurn:
    content: str
    reasoning: str
    tool_calls: list[ToolCall]
    usage: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)
