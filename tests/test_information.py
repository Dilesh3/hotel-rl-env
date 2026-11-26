"""The information boundary of the daily context: no hidden value
reaches any day's messages, and the system prompt states mechanics without strategy tips.

Hidden values are banned, not public columns: `pickup` is a public forecast column and a
contracted group's pickup is visible after its cut-off, so the test bans `max_rate`, `pickup_frac`,
complaint severities, beta, the `mkt_*` curve and a shock's name before its `news_day`.
tests/tools/test_no_leaks.py scans every tool's text and data the same way; this test
covers what only the daily context adds: settings, the change log, KPI history and memory.
"""

from __future__ import annotations

import json
import re

import pytest

from hotel_rl_env.chat.context import build_day_messages
from hotel_rl_env.chat.memory import Memory, memory_tool_schemas
from hotel_rl_env.chat.prompt import system_prompt
from hotel_rl_env.config import list_scenarios
from hotel_rl_env.env import HotelEnv
from hotel_rl_env.sim import labour
from hotel_rl_env.tools import openai_tool_schemas

BANNED = re.compile(r"max_rate|pickup_frac|severity|\bbeta\b|\bmkt_|elasticity", re.IGNORECASE)


def _agent_actions(env: HotelEnv) -> list[dict]:
    """A busy, deterministic day: price changes (some rejected), headcount, marketing, and an
    answer to every open inbox item, including counters that groups may refuse."""
    sim = env.sim
    t = sim.state.day
    last = sim.horizon - 1
    acts: list[dict] = []
    if t % 3 == 0:
        a, b = t, min(t + 6, last)
        bar = round(sim.state.bar[a] * (1.1 if t % 2 else 0.9), 2)
        acts.append(
            {
                "tool": "set_prices",
                "args": {"changes": [{"from_night": a, "to_night": b, "bar": bar}]},
            }
        )
    if t % 7 == 1:
        acts.append(
            {
                "tool": "set_prices",
                "args": {"changes": [{"from_night": t, "to_night": t, "bar": 1e6}]},
            }
        )
        hk = sim.state.departments["housekeeping"].approved
        acts.append(
            {"tool": "set_headcount", "args": {"department": "housekeeping", "approved": hk + 1}}
        )
        acts.append({"tool": "set_marketing_budget", "args": {"daily_amount": 50 + t}})
    for item in sim.view_inbox()["open"]:
        if item["type"] == "group_request":
            offered = item["params"]["offered"]
            args = (
                {"event_id": item["id"], "option": "counter", "amount": round(offered * 1.3, 2)}
                if t % 2
                else {"event_id": item["id"], "option": "accept"}
            )
        elif "apologize" in item["options"]:
            args = {"event_id": item["id"], "option": "apologize"}
        else:
            continue
        acts.append({"tool": "respond_to_event", "args": args})
    return acts


def _with_other_hidden_values(env: HotelEnv, mem: Memory) -> list[dict]:
    """The day's messages rebuilt with every hidden value changed (a group's maximum rate and
    pickup, a complaint's severity, a block's pickup fraction), then restored. Past outcomes may
    depend on them; today's context must not, given those outcomes."""
    st = env.sim.state
    saved = [dict(ev.hidden) for ev in st.events], [g.pickup_frac for g in st.groups]
    for ev in st.events:
        h = ev.hidden
        if "max_rate" in h:
            h["max_rate"] = h["max_rate"] * 1.37 + 11
        if "pickup" in h:
            h["pickup"] = 1 - h["pickup"] / 2
        if "severity" in h:
            h["severity"] = "severe" if h["severity"] != "severe" else "mild"
    for g in st.groups:
        g.pickup_frac = 1 - g.pickup_frac / 2
    try:
        return build_day_messages(env, mem.notes, mem.plan)
    finally:
        for ev, h in zip(st.events, saved[0], strict=True):
            ev.hidden = h
        for g, f in zip(st.groups, saved[1], strict=True):
            g.pickup_frac = f


@pytest.mark.parametrize("scenario", list_scenarios())
def test_no_hidden_values_in_the_day_messages(scenario: str) -> None:
    env = HotelEnv(scenario, max_tool_calls_per_day=50)
    env.reset(0)
    mem = Memory()
    answered = 0
    while not env.sim.done:
        t = env.sim.state.day
        msgs = build_day_messages(env, mem.notes, mem.plan)
        blob = msgs[0]["content"] + "\n" + msgs[1]["content"]
        hit = BANNED.search(blob)
        assert hit is None, (t, blob[max(0, hit.start() - 80) : hit.end() + 80])
        for s in env.cfg.shocks:
            if s.news_day is None or t < s.news_day:
                assert s.name not in blob, (t, s.name)
        assert _with_other_hidden_values(env, mem) == msgs, t
        mem.write(t, {"text": f"day {t} note"})
        for a in _agent_actions(env):
            answered += a["tool"] == "respond_to_event"
            env.step(a)
        env.step({"tool": "end_day"})
    assert answered > 0


def test_the_system_prompt_gives_no_strategy_tips() -> None:
    env = HotelEnv("goa_boutique_offseason")
    env.reset(0)
    told = (system_prompt() + env.hotel_facts_text()).lower()
    for leak in ("elasticity", "willingness", "adstock", "mkt_", "lognormal", "beta"):
        assert leak not in told, leak
    for tip in ("raise prices when", "lower them when", "you should", "tips:", "a good gm"):
        assert tip not in system_prompt().lower(), tip


def test_schemas_have_no_null_defaults() -> None:
    assert '"default": null' not in json.dumps([*openai_tool_schemas(), *memory_tool_schemas()])


FTE_SENTENCE = re.compile(r"one FTE works \w+ \d+-hour shifts a week")
LOOKUPS = ("get_forecast", "get_performance", "get_operations", "read_inbox")


def _agent_texts(env: HotelEnv) -> list[str]:
    """Every text an agent reads in a morning: the day messages (system prompt with the hotel
    facts, briefing), the four lookups and the tool schemas."""
    texts = [m["content"] for m in build_day_messages(env, [], "")]
    texts += [env.step({"tool": t, "args": {}})[0].text for t in LOOKUPS]
    return [*texts, json.dumps(env.tool_schemas())]


@pytest.mark.parametrize("scenario", list_scenarios())
def test_every_text_states_the_simulated_workweek(scenario: str) -> None:
    """The FTE sentence is the same in the facts, the operations lookup and the headcount schema,
    and matches the simulated shifts per FTE; salaried staff are not called hourly; the
    maintenance work shown (coverage floor plus repairs) is not labelled repair work (review
    finding)."""
    words = {5: "five", 6: "six", 7: "seven"}[round(7 * labour.SHIFTS_PER_FTE_DAY)]
    want = f"one FTE works {words} {labour.SHIFT_HOURS}-hour shifts a week"
    env = HotelEnv(scenario, max_tool_calls_per_day=50)
    env.reset(0)
    for _ in range(8):  # a closed week: maintenance need comes from this season
        env.step({"tool": "end_day"})
    texts = _agent_texts(env)
    found = [m for t in texts for m in FTE_SENTENCE.findall(t)]
    assert len(found) >= 3 and set(found) == {want}, found
    blob = "\n".join(texts)
    assert "hourly staff" not in blob
    assert "repair work" not in blob
