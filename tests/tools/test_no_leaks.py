"""No oracle-only value reaches any tool output: a group's maximum rate
and pickup, a complaint's severity, beta and the marketing curve, and a shock's name before its
news day. Checked over a whole season of every public scenario, on every lookup's text and data,
the flash report and the hotel facts."""

from __future__ import annotations

import json

import pytest

from hotel_rl_env.config import list_scenarios, load_scenario
from hotel_rl_env.currency import rupees
from hotel_rl_env.sim.engine import Simulation
from hotel_rl_env.tools import dispatch, render_briefing, render_hotel_facts

HIDDEN_KEYS = {"max_rate", "pickup", "pickup_frac", "severity", "hidden", "beta", "elasticity"}
HIDDEN_PREFIXES = ("mkt_",)
# Every params key an open inbox item may show (pickup and severity live in `hidden`).
PUBLIC_PARAMS = {
    "nights",
    "block_id",
    "offered",
    "ancillary",
    "cutoff_day",
    "booking_id",
    "stay_value",
}


def _keys(x: object):
    if isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from _keys(v)
    elif isinstance(x, list):
        for v in x:
            yield from _keys(v)


@pytest.mark.parametrize("scenario", list_scenarios())
def test_no_hidden_values_in_tool_output(scenario: str):
    cfg = load_scenario(scenario)
    sim = Simulation(cfg, 0, with_history=False)
    seen_events = 0
    while not sim.done:
        d = sim.state.day
        outputs = [
            dispatch(sim, "read_inbox", {}),
            dispatch(sim, "get_forecast", {"from_night": d, "to_night": sim.horizon - 1}),
            dispatch(sim, "get_operations", {}),
            dispatch(sim, "get_performance", {"days": 3}),
        ]
        texts = [o.text for o in outputs] + [render_briefing(sim.view_briefing())]
        texts.append(render_hotel_facts(sim.view_hotel_facts()))
        data = [o.data for o in outputs] + [sim.view_briefing(), sim.view_hotel_facts()]
        for key in _keys(data):
            assert key not in HIDDEN_KEYS and not key.startswith(HIDDEN_PREFIXES), (d, key)
        blob = "\n".join(texts) + json.dumps(data)
        for s in cfg.shocks:
            if s.news_day is None or d < s.news_day:
                assert s.name not in blob, (d, s.name)
        for ev in sim.state.events:
            if ev.status != "open" or not ev.options:
                continue
            seen_events += 1
            if "max_rate" in ev.hidden:  # a rupee figure: never printed or returned
                rate = ev.hidden["max_rate"]
                assert rupees(ev.params["offered"]) in blob  # the check reads the env's format
                for leak in (
                    rupees(rate, paise=True),
                    f"{rate:.2f}",
                ):  # exact: whole rupees collide
                    assert leak not in blob, (d, ev.params["block_id"], leak)
        inbox = outputs[0].data
        for item in inbox["open"]:
            assert set(item["params"]) <= PUBLIC_PARAMS, item["params"]
        sim.end_day()
    assert seen_events > 0
