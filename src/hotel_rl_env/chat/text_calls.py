"""Reasoning and tool calls written as text: `<think>` blocks, and calls a small model writes in its
message instead of as structured tool calls (JSON lines, `<tool_call>` blocks, `name(k=v)`).
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

from hotel_rl_env.chat.types import ToolCall

_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def split_think(content: str | None) -> tuple[str, str]:
    """Strip `<think>...</think>` blocks from `content`; return (content, reasoning).

    Also handles an unclosed leading `<think>` (truncated output: all of it is reasoning) and an
    orphan `</think>` (the server ate the opening tag: everything before it is reasoning).
    """
    if not content:
        return "", ""
    parts = [m.strip() for m in _THINK.findall(content)]
    rest = _THINK.sub("", content)
    if "<think>" in rest:
        before, _, after = rest.partition("<think>")
        parts.append(after.strip())
        rest = before
    elif "</think>" in rest:
        before, _, after = rest.partition("</think>")
        parts.insert(0, before.strip())
        rest = after
    return rest.strip(), "\n".join(p for p in parts if p)


_PY_LINE_PREFIX = re.compile(r"^(?:[-*`\s]|\d+[.)]\s)+")
_JSON_START = re.compile(
    r"^[ \t]*(?:(?:[-*]|\d+[.)])[ \t]+)?(?:<tool_call>\s*)?(?:```(?:json)?\s*)?(?=[{\[])",
    re.MULTILINE,
)


def _json_call(obj: Any, known: set[str]) -> tuple[str, str] | None:
    """(name, arguments JSON string) of a call-shaped JSON object, else None."""
    if not isinstance(obj, dict):
        return None
    name = obj.get("name", obj.get("tool"))  # the env's own examples use {"tool", "args"}
    if not isinstance(name, str) or name not in known:
        return None
    args = next((obj[k] for k in ("arguments", "parameters", "args") if k in obj), {})
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            return None
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None
    return name, json.dumps(args)


def _python_call(line: str, known: set[str]) -> tuple[str, str] | None:
    line = line.strip().removeprefix("<tool_call>").removesuffix("</tool_call>")
    line = _PY_LINE_PREFIX.sub("", line.strip()).rstrip("`").strip()
    name = line.partition("(")[0]
    if name not in known or not line.endswith(")"):
        return None
    try:
        node = ast.parse(line, mode="eval").body
    except SyntaxError, ValueError, MemoryError, RecursionError:
        return None
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        return None
    args: dict[str, Any] = {}
    for kw in node.keywords:
        if kw.arg is None:
            continue
        try:
            args[kw.arg] = ast.literal_eval(kw.value)
        except ValueError, SyntaxError, TypeError, MemoryError, RecursionError:
            return None  # an argument we cannot read safely: skip the whole call
    return name, json.dumps(args)  # raises for non-JSON literals (sets, bytes): caller skips


def parse_text_tool_calls(content: str, known_tools: set[str], start: int = 0) -> list[ToolCall]:
    """Tool calls a small model wrote as text, in order of appearance: line-anchored JSON objects
    or arrays (optionally after a ```json fence, a `<tool_call>` tag or a bullet/number prefix) and
    `tool_name(k=v)` lines. JSON embedded mid-sentence is ignored (reasoning often quotes calls).
    Only `known_tools` count; malformed fragments are skipped and this never raises. Ids are
    `text_call_<start + n>`."""
    found: list[tuple[int, str, str]] = []
    try:
        spans: list[tuple[int, int]] = []
        decoder = json.JSONDecoder()
        for m in _JSON_START.finditer(content):
            i = m.end()
            if any(a <= i < b for a, b in spans):
                continue
            try:
                obj, end = decoder.raw_decode(content, i)
            except json.JSONDecodeError, RecursionError:
                continue
            spans.append((i, end))  # even a rejected object: its interior is not re-scanned
            for o in obj if isinstance(obj, list) else [obj]:
                try:
                    call = _json_call(o, known_tools)
                except Exception:
                    continue
                if call:
                    found.append((i, *call))
        pos = 0
        for line in content.split("\n"):
            if not any(a <= pos < b for a, b in spans):
                try:
                    call = _python_call(line, known_tools)
                except Exception:
                    call = None
                if call:
                    found.append((pos, *call))
            pos += len(line) + 1
    except Exception:
        return []
    found.sort(key=lambda f: f[0])
    return [
        ToolCall(id=f"text_call_{start + n}", name=name, arguments=args)
        for n, (_, name, args) in enumerate(found)
    ]
