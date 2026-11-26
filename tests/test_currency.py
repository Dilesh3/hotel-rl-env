"""Rupee formatting: the symbol, Indian digit grouping, signs and paise."""

from __future__ import annotations

import json

import pytest

from hotel_rl_env.chat.context import build_day_messages
from hotel_rl_env.config import list_scenarios
from hotel_rl_env.currency import group_indian, rupees
from hotel_rl_env.env import HotelEnv


@pytest.mark.parametrize(
    ("n", "s"),
    [(0, "0"), (999, "999"), (1000, "1,000"), (123456, "1,23,456"), (12345678, "1,23,45,678")],
)
def test_group_indian(n: int, s: str) -> None:
    assert group_indian(n) == s


def test_rupees_signs_and_rounding() -> None:
    assert rupees(7500) == "₹7,500"
    assert rupees(-5000) == "-₹5,000"
    assert rupees(1234.5, paise=True) == "₹1,234.50"
    assert rupees(123456.789, paise=True) == "₹1,23,456.79"
    assert rupees(0.4) == "₹0"
    assert rupees(-0.4) == "₹0"
    assert rupees(-0.004, paise=True) == "₹0.00"
    assert rupees(999.995, paise=True) == "₹1,000.00"


@pytest.mark.parametrize("name", list_scenarios())
def test_no_dollar_anywhere(name: str) -> None:
    env = HotelEnv(name)
    obs, _ = env.reset(0)
    text = (
        env.hotel_facts_text()
        + obs.text
        + json.dumps(env.tool_schemas(), ensure_ascii=False)
        + json.dumps(build_day_messages(env, [], ""), ensure_ascii=False)
    )
    assert "$" not in text
    assert "dollar" not in text.lower()
    assert "₹" in text
