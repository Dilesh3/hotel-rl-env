"""The chat backend protocol and the helpers the provider backends share.

A backend turns the conversation (OpenAI-format messages) and the tool schemas into one
`chat.types.AssistantTurn`. Messages may carry private `_`-prefixed keys (the raw provider payload
under `"_raw"`); `public_messages` strips them before anything is sent.
"""

from __future__ import annotations

from typing import Any, Protocol

from hotel_rl_env.chat.types import AssistantTurn


class ChatBackend(Protocol):
    name: str
    model: str

    def complete(self, messages: list[dict], tools: list[dict]) -> AssistantTurn: ...


def public_messages(messages: list[dict]) -> list[dict]:
    """The messages without private (`_`-prefixed) keys, as sent to a provider."""
    return [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]


def as_dict(obj: Any) -> dict:
    """A provider SDK object (pydantic model, dict, plain object or None) as a dict."""
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return dict(vars(obj))
