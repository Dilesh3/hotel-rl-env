"""A call's JSON arguments: one strict parser for every reader (the tool registry, the env's
decision log, the chat env, the memory tools and `play`), and the form a trajectory records them
in, so that replaying a record runs the same call, valid or not."""

from __future__ import annotations

import json
import math
import numbers
import operator

from hotel_rl_env.sim.checks import shown


def _refuse_constant(name: str) -> object:
    raise ValueError(f"{name} is not a JSON number")


def _finite_float(text: str) -> float:
    v = float(text)
    if not math.isfinite(v):  # 1e400 parses to infinity
        raise ValueError(f"{text} is out of range")
    return v


def plain_number(value: object) -> object:
    """`json.dumps`' `default` hook: an integer type (numpy's) as int, a real type as float;
    anything else stays unserialisable (TypeError)."""
    if isinstance(value, numbers.Integral):
        return operator.index(value)
    if isinstance(value, numbers.Real):
        return float(value)
    raise TypeError(f"{type(value).__name__} is not JSON")


def to_json(value: object) -> str:
    """Strict JSON for a call's arguments: numpy numbers as plain numbers, NaN and infinities
    refused (ValueError), other non-JSON objects refused (TypeError)."""
    return json.dumps(value, allow_nan=False, default=plain_number)


def strict_loads(text: str) -> object:
    """`json.loads` that refuses NaN, Infinity and out-of-range numbers (`ValueError`, as for
    malformed JSON)."""
    return json.loads(text, parse_constant=_refuse_constant, parse_float=_finite_float)


def parse_json_args(raw: object) -> object:
    """The arguments as the env reads them: a JSON string parsed strictly (NaN, Infinity and
    out-of-range numbers raise `ValueError`, as does malformed JSON), a blank string or None as
    {}, anything else as given. The caller rejects a result that is not a dict."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if isinstance(raw, str):
        return strict_loads(raw)
    return raw


def record_args(raw: object) -> object:
    """The arguments as a trajectory records them: the parsed object when they parse to one
    (blank is {}), else the raw value unchanged, so a replay parses and rejects it the same way.
    (Recording `"null"` as None, or a double-encoded object as its inner string, would replay
    as a different call.) Numpy numbers are recorded as plain numbers; a Python value that strict
    JSON cannot hold is kept as its repr (`checks.shown`)."""
    try:
        parsed = parse_json_args(raw)
    except ValueError:
        parsed = None
    value = parsed if isinstance(parsed, dict) else raw
    try:
        return json.loads(to_json(value))
    except TypeError, ValueError:
        return shown(value)


def as_called(raw: object) -> object:
    """The arguments a call runs with: `raw`, unless it is a Python value strict JSON cannot hold
    (NaN, an infinity, an integer too long to write, a set): then the text it is recorded as,
    which does not parse. So every call runs exactly as its record replays."""
    rec = record_args(raw)
    return rec if isinstance(rec, str) and not isinstance(raw, str) else raw
