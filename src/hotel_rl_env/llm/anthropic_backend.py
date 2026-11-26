"""Claude via the Messages API. Tested with fake clients only: no paid calls."""

from __future__ import annotations

import json
from typing import Any

from hotel_rl_env.chat.types import AssistantTurn, ToolCall
from hotel_rl_env.llm.backend import as_dict

ANTHROPIC_BETAS = ["server-side-fallback-2026-07-01"]
DEFAULT_MODEL = "claude-opus-5-5"


class ModelRefusal(RuntimeError):
    """The response stopped with `stop_reason: "refusal"` (every model in the fallback chain
    declined). Raised so the runner retries it and records a backend error, not an empty turn."""


def _get(block: Any, key: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


def _block_dict(block: Any) -> dict:
    if isinstance(block, dict):
        return dict(block)
    if hasattr(block, "model_dump"):
        # by alias: the API's names, not the SDK's (a fallback block's `from`, not `from_`);
        # dropping nulls (e.g. `citations: None`) keeps the replay semantically unchanged
        return block.model_dump(mode="json", by_alias=True, exclude_none=True)
    return dict(vars(block))


def _boundary(blocks: list) -> int:
    """The index of the last `fallback` block (-1 if none). Blocks before it come from a model
    that declined mid-output."""
    return max((i for i, b in enumerate(blocks) if _get(b, "type") == "fallback"), default=-1)


def _echo_blocks(blocks: list[dict]) -> list[dict]:
    """A recorded turn's blocks as they may be sent back. The API's rule for a mid-output
    fallback: thinking, tool_use and other model-internal blocks before the last `fallback` block
    are omitted, while text and the boundary itself stay where they were (this backend declares
    no server tools, so there are no paired server-tool blocks to keep)."""
    cut = _boundary(blocks)
    if cut < 0:  # no fallback: the turn goes back exactly as it came
        return [dict(b) for b in blocks]
    head = [b for b in blocks[:cut] if b.get("type") in ("text", "fallback")]
    return [dict(b) for b in head + blocks[cut:]]


def anthropic_tools(tools: list[dict]) -> list[dict]:
    out = []
    for t in tools:
        f = t.get("function", t)
        out.append(
            {
                "name": f["name"],
                "description": f.get("description", ""),
                "input_schema": f.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return out


def anthropic_messages(messages: list[dict]) -> tuple[str, list[dict]]:
    """(system text, Messages API messages); consecutive same-role messages are merged."""
    system: list[str] = []
    out: list[dict] = []

    def push(role: str, blocks: list[dict]) -> None:
        if out and out[-1]["role"] == role:
            prev = out[-1]["content"]
            if isinstance(prev, str):
                prev = [{"type": "text", "text": prev}]
            out[-1]["content"] = prev + blocks
        else:
            out.append({"role": role, "content": blocks})

    for m in messages:
        role = m["role"]
        if role == "system":
            system.append(m.get("content") or "")
        elif role == "user":
            text = m.get("content") or ""
            if out and out[-1]["role"] == "user":
                push("user", [{"type": "text", "text": text}])
            else:
                out.append({"role": "user", "content": text})
        elif role == "assistant":
            raw = m.get("_raw") or {}
            if (
                raw.get("provider") == "anthropic"
                and isinstance(raw.get("content"), list)
                and raw["content"]
            ):
                push("assistant", _echo_blocks(raw["content"]))
                continue
            blocks: list[dict] = []
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": fn["name"],
                        "input": args if isinstance(args, dict) else {},
                    }
                )
            push("assistant", blocks or [{"type": "text", "text": "(no output)"}])
        elif role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": m["tool_call_id"],
                "content": m.get("content") or "",
            }
            push("user", [block])
    return "\n\n".join(system), out


class AnthropicBackend:
    """Claude via the Messages API: adaptive thinking, effort, server fallbacks."""

    name = "anthropic"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 16000,
        effort: str = "medium",
        client: Any = None,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:  # lazy: the SDK resolves credentials on first use
            import anthropic

            self._client = anthropic.Anthropic(max_retries=0)  # the runner owns retries
        return self._client

    def complete(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        system, converted = anthropic_messages(messages)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": converted,
            "tools": anthropic_tools(tools),
            "output_config": {"effort": self.effort},
            "betas": list(ANTHROPIC_BETAS),
            "fallbacks": "default",
        }
        if system:
            kwargs["system"] = system
        resp = self.client.beta.messages.create(**kwargs)
        if getattr(resp, "stop_reason", None) == "refusal":
            details = getattr(resp, "stop_details", None)
            raise ModelRefusal(
                f"stop_reason refusal (category {_get(details, 'category')}): "
                f"{_get(details, 'explanation')}"
            )
        texts: list[str] = []
        thoughts: list[str] = []
        calls: list[ToolCall] = []
        cut = _boundary(resp.content)
        for i, block in enumerate(resp.content):
            kind = _get(block, "type")
            if kind == "text":
                texts.append(_get(block, "text", ""))
            elif kind == "thinking":
                thoughts.append(_get(block, "thinking", "") or "")
            elif kind == "tool_use" and i > cut:  # a declined model's call is never run
                calls.append(
                    ToolCall(
                        id=_get(block, "id"),
                        name=_get(block, "name"),
                        arguments=json.dumps(_get(block, "input") or {}),
                    )
                )
        return AssistantTurn(
            content="".join(texts).strip(),
            reasoning="\n".join(t for t in thoughts if t),
            tool_calls=calls,
            usage=as_dict(getattr(resp, "usage", None)),
            raw={"provider": "anthropic", "content": [_block_dict(b) for b in resp.content]},
        )
