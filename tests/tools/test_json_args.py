"""One parser for a call's JSON arguments (env, chat env, memory tools, play), and the form a
trajectory records them in, so that a replay runs the same call."""

from __future__ import annotations

import json
import math

import pytest

from hotel_rl_env.tools.json_args import parse_json_args, record_args


@pytest.mark.parametrize("blank", [None, "", "   "])
def test_no_arguments_are_an_empty_object(blank: object) -> None:
    assert parse_json_args(blank) == {}
    assert record_args(blank) == {}


def test_objects_parse_and_are_recorded_parsed() -> None:
    assert parse_json_args('{"a": 1}') == {"a": 1}
    assert record_args('{"a": 1}') == {"a": 1}
    assert record_args({"a": 1}) == {"a": 1}


@pytest.mark.parametrize("text", ['{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}', "1e400"])
def test_non_finite_numbers_are_not_json(text: str) -> None:
    with pytest.raises(ValueError):
        parse_json_args(text)
    assert record_args(text) == text  # recorded as given: a replay fails to parse it too


@pytest.mark.parametrize("text", ["null", "[]", "3", '"x"', json.dumps(json.dumps({"a": 1}))])
def test_json_that_is_not_an_object_is_recorded_as_given(text: str) -> None:
    """Recording `null` as None, or a double-encoded object as its inner string, would replay
    as a different call (None reads as no arguments; the inner string parses to an object)."""
    parse_json_args(text)  # valid JSON: the env rejects it as not an object
    assert record_args(text) == text


def test_unparsable_text_is_recorded_as_given() -> None:
    assert record_args("{oops") == "{oops"


def test_a_python_object_that_json_cannot_hold_is_recorded_as_its_repr() -> None:
    nan = {"a": math.nan}
    assert record_args(nan) == repr(nan)
    assert record_args({"a": {1, 2}}) == repr({"a": {1, 2}})


def test_numpy_numbers_are_recorded_as_plain_numbers() -> None:
    """A numpy number (RL code passes them) is recorded as the Python number it is, so the record
    replays as the same valid call (review Focus 4)."""
    import numpy as np

    rec = record_args({"daily_amount": np.int64(1500), "share": np.float32(2.5)})
    assert isinstance(rec, dict) and rec == {"daily_amount": 1500, "share": 2.5}
    assert type(rec["daily_amount"]) is int and type(rec["share"]) is float


def test_an_integer_too_long_to_write_is_recorded_as_unparsable_text() -> None:
    """repr() of a 5,000-digit integer raises; the record is a string that replays as invalid."""
    rec = record_args({"daily_amount": 10**5000})
    assert isinstance(rec, str)
    with pytest.raises(ValueError):
        parse_json_args(rec)
