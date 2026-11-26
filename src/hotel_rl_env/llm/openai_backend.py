"""Any OpenAI-compatible chat API (vLLM, SGLang, a hosted API), with a fallback for calls written
as text."""

from __future__ import annotations

import json
from typing import Any

from hotel_rl_env.chat.text_calls import parse_text_tool_calls, split_think
from hotel_rl_env.chat.types import AssistantTurn, ToolCall
from hotel_rl_env.llm.backend import as_dict, public_messages

# A reasoning model can spend thousands of tokens thinking; a truncated turn loses its calls.
OPENAI_MAX_TOKENS = 8192
DEFAULT_BASE_URL = "http://localhost:8000/v1"  # a local vLLM server
DEFAULT_TIMEOUT = 600.0  # seconds per request: a reasoning model can be slow


class OpenAICompatBackend:
    """Any OpenAI-compatible chat API (a local vLLM server by default)."""

    name = "openai"

    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str = "EMPTY",
        temperature: float = 0.6,
        timeout: float = DEFAULT_TIMEOUT,
        max_tokens: int = OPENAI_MAX_TOKENS,
        client: Any = None,
        extra_body: dict | None = None,
    ) -> None:
        """`timeout` (s) covers a long reasoning turn on a slow local server. `extra_body` is
        merged into every request (server-specific options)."""
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.extra_body = extra_body
        self._client = client
        self._text_calls = 0  # ids for calls parsed from text stay unique across turns

    @property
    def client(self) -> Any:
        if self._client is None:
            import openai

            # max_retries=0: the runner owns retries (and their logging and abort logic).
            self._client = openai.OpenAI(
                base_url=self.base_url, api_key=self.api_key, timeout=self.timeout, max_retries=0
            )
        return self._client

    def complete(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        extra = {} if self.extra_body is None else {"extra_body": self.extra_body}
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=public_messages(messages),
            tools=tools,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **extra,
        )
        msg = resp.choices[0].message
        content, think = split_think(msg.content)
        extra = getattr(msg, "model_extra", None) or {}
        field_reasoning = (
            getattr(msg, "reasoning", None)
            or getattr(msg, "reasoning_content", None)
            or extra.get("reasoning")
            or extra.get("reasoning_content")
            or ""
        )
        reasoning = "\n".join(p for p in (str(field_reasoning).strip(), think) if p)
        calls = []
        for i, tc in enumerate(msg.tool_calls or []):
            args = tc.function.arguments
            if args is None:
                args = ""
            elif not isinstance(args, str):  # some servers send a parsed object
                args = json.dumps(args)
            calls.append(ToolCall(id=tc.id or f"call_{i}", name=tc.function.name, arguments=args))
        raw = as_dict(msg)
        if not calls and content:
            known = {t.get("function", t).get("name") for t in tools}
            calls = parse_text_tool_calls(content, known, self._text_calls)
            if calls:
                self._text_calls += len(calls)
                raw["text_tool_calls"] = True
        return AssistantTurn(
            content=content,
            reasoning=reasoning,
            tool_calls=calls,
            usage=as_dict(getattr(resp, "usage", None)),
            raw=raw,
        )
