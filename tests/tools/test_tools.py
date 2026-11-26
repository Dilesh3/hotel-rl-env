"""The tool layer: ten tools, all-or-nothing batches, REJECTED messages with a corrected
example, success texts that echo the resulting state, and the text renderers."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from hotel_rl_env.config import load_scenario
from hotel_rl_env.currency import rupees
from hotel_rl_env.sim.engine import Simulation
from hotel_rl_env.tools import (
    SPECS,
    TOOLS,
    ToolError,
    ToolResult,
    dispatch,
    openai_tool_schemas,
    render_briefing,
    render_hotel_facts,
)

ORDER = [
    "get_forecast",
    "get_performance",
    "get_operations",
    "read_inbox",
    "set_prices",
    "set_overbooking",
    "set_headcount",
    "set_marketing_budget",
    "respond_to_event",
    "end_day",
]
LOOKUPS = ORDER[:4]
PREFIX = "REJECTED: nothing changed"


def _walk(x: object):
    if isinstance(x, dict):
        yield x
        for v in x.values():
            yield from _walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from _walk(v)


def _sim(name: str = "goa_boutique_offseason", seed: int = 0, history: bool = False) -> Simulation:
    return Simulation(load_scenario(name), seed, with_history=history)


@pytest.fixture
def sim() -> Simulation:
    return _sim()


def _reject(sim: Simulation, tool: str, args: object) -> str:
    before = copy.deepcopy(sim.state)
    with pytest.raises(ToolError) as ei:
        dispatch(sim, tool, args)
    assert sim.state == before
    msg = str(ei.value)
    assert msg.startswith(PREFIX), msg
    return msg


def _example(msg: str) -> dict[str, Any]:
    """The corrected example call at the end of a rejection message."""
    assert "Example: " in msg, msg
    call = json.loads(msg.rsplit("Example: ", 1)[1])
    assert set(call) == {"tool", "args"}
    return call


def _example_runs(sim: Simulation, msg: str) -> ToolResult:
    call = _example(msg)
    return dispatch(copy.deepcopy(sim), call["tool"], call["args"])


# ------------------------------------------------------------------ the table


def test_ten_tools_in_order():
    assert [s.name for s in SPECS] == ORDER
    assert list(TOOLS) == ORDER
    assert [s.name for s in SPECS if s.kind == "lookup"] == LOOKUPS
    assert TOOLS["end_day"].kind == "control"
    assert {TOOLS[n].kind for n in ORDER[4:9]} == {"decision"}


def test_every_tool_runs_its_own_handler():
    """Each ToolSpec names its handler; a handler named after another tool is a wiring slip.
    end_day alone has none: HotelEnv.step runs it."""
    for name, spec in TOOLS.items():
        assert spec.name == name
        handler = spec.handler
        assert handler is None if name == "end_day" else handler and handler.__name__ == name


def test_schemas_valid_and_use_one_vocabulary():
    schemas = openai_tool_schemas()
    assert [s["function"]["name"] for s in schemas] == ORDER
    for s in schemas:
        fn = s["function"]
        assert s["type"] == "function" and fn["name"] and fn["description"]
        params = fn["parameters"]
        assert params["type"] == "object" and "properties" in params
        text = json.dumps(params)
        assert "$ref" not in text and "$defs" not in text
        for node in _walk(params):
            if node is not params["properties"]:
                assert "title" not in node
    p = {s["function"]["name"]: s["function"]["parameters"] for s in schemas}
    assert p["end_day"] == {"type": "object", "properties": {}}
    item = p["set_prices"]["properties"]["changes"]["items"]
    assert set(item["required"]) == {"from_night", "to_night", "bar"}
    item = p["set_overbooking"]["properties"]["changes"]["items"]
    assert set(item["required"]) == {"from_night", "to_night", "rooms"}
    assert set(p["set_headcount"]["required"]) == {"department", "approved"}
    assert p["set_headcount"]["properties"]["department"]["enum"] == [
        "housekeeping",
        "front_desk",
        "maintenance",
    ]
    assert p["set_marketing_budget"]["required"] == ["daily_amount"]
    assert set(p["respond_to_event"]["required"]) == {"event_id", "option"}
    assert set(p["get_forecast"]["properties"]) == {"from_night", "to_night"}
    assert set(p["get_performance"]["properties"]) == {"days"}


# ------------------------------------------------------------------ lookups


def test_lookups_text_and_json():
    sim = _sim(history=True)
    for _ in range(3):
        sim.end_day()
    for name in LOOKUPS:
        for args in (None, "", {}, "{}"):
            res = dispatch(sim, name, args)
            assert isinstance(res, ToolResult) and res.text
            assert json.loads(json.dumps(res.data)) == res.data


def test_forecast_rows_and_definition(sim: Simulation):
    res = dispatch(sim, "get_forecast", {"from_night": 2, "to_night": 4})
    assert [r["night"] for r in res.data["nights"]] == [2, 3, 4]
    rows = [ln for ln in res.text.splitlines() if ln.split(" ", 1)[0].isdigit()]
    assert [int(r.split()[0]) for r in rows] == [2, 3, 4]
    assert "assumes the starting marketing budget; independent of our prices" in res.text
    assert "15%" in res.text
    default = dispatch(sim, "get_forecast", {})
    assert [r["night"] for r in default.data["nights"]] == list(range(0, 14))
    msg = _reject(sim, "get_forecast", {"from_night": 5, "to_night": 1})
    assert "after" in msg
    _example_runs(sim, msg)


def test_performance_has_last_season_and_conversion():
    sim = _sim(history=True)
    for _ in range(9):
        sim.end_day()
    text = dispatch(sim, "get_performance", {"days": 9}).text
    for word in ("Occupancy", "ADR", "RevPAR", "MPI", "conversion", "Last season", "wash"):
        assert word.lower() in text.lower(), word
    assert len(dispatch(sim, "get_performance", {"days": 2}).data["nights"]) == 2
    msg = _reject(sim, "get_performance", {"days": 0})
    _example_runs(sim, msg)


def test_operations_lists_headcount_and_rooms():
    sim = _sim("nagpur_aging_property")
    text = dispatch(sim, "get_operations", {}).text
    for word in ("housekeeping", "front_desk", "maintenance", "approved", "filled", "pending"):
        assert word in text
    assert "out of order" in text.lower() and "PM overdue" in text
    assert "premium" in text.lower()


# ------------------------------------------------------------------ set_prices


@pytest.mark.parametrize(
    "changes",
    [
        [{"from_night": 3, "to_night": 1, "bar": 6000}],  # reversed range
        [{"from_night": 0, "to_night": 99, "bar": 6000}],  # outside season
        [{"from_night": 0, "to_night": 2, "bar": -5}],  # negative price
        [
            {"from_night": 1, "to_night": 5, "bar": 6000},
            {"from_night": 4, "to_night": 6, "bar": 6500},
        ],  # overlap
        [{"from_night": 0, "to_night": 2, "bar": 6000}, {"from_night": 3, "to_night": 2}],
        [{"from_night": 0, "to_night": 2, "bar": "cheap"}],  # wrong type (schema)
        [],  # empty batch
    ],
)
def test_bad_price_batch_rejected_whole_no_state_change(sim: Simulation, changes):
    msg = _reject(sim, "set_prices", {"changes": changes})
    res = _example_runs(sim, msg)
    assert res.text.startswith("OK")


def test_price_errors_are_per_entry(sim: Simulation):
    msg = _reject(
        sim,
        "set_prices",
        {
            "changes": [
                {"from_night": 0, "to_night": 2, "bar": 6000},
                {"from_night": 5, "to_night": 3, "bar": 6000},
                {"from_night": 6, "to_night": 7, "bar": 1e6},
            ]
        },
    )
    assert "change 1" in msg and "change 2" in msg and "change 0" not in msg.split("Example")[0]


def test_past_night_rejected(sim: Simulation):
    for _ in range(3):
        sim.end_day()
    msg = _reject(sim, "set_prices", {"changes": [{"from_night": 1, "to_night": 5, "bar": 6000}]})
    assert "past" in msg
    ex = _example(msg)
    assert ex["args"]["changes"][0]["from_night"] == 3
    _example_runs(sim, msg)


def test_set_prices_echoes_the_ladder(sim: Simulation):
    res = dispatch(
        sim,
        "set_prices",
        {
            "changes": [
                {"from_night": 0, "to_night": 9, "bar": 5550},
                {"from_night": 10, "to_night": 44, "bar": 6125},
            ]
        },
    )
    assert res.text.startswith("OK")
    assert sim.state.bar[0] == 5550 and sim.state.bar[44] == 6125
    assert "nights 0-9 ₹5,550" in res.text and "nights 10-44 ₹6,125" in res.text
    assert "₹7,550" in res.text  # premium = BAR + 2,000 (goa's differential)
    assert res.data["ok"] is True


# ------------------------------------------------------------------ the other decisions


@pytest.mark.parametrize(
    "changes",
    [
        [{"from_night": 0, "to_night": 3, "rooms": 99}],
        [{"from_night": 0, "to_night": 3, "rooms": -1}],
        [{"from_night": 0, "to_night": 3, "rooms": 1.5}],
        [
            {"from_night": 0, "to_night": 3, "rooms": 2},
            {"from_night": 2, "to_night": 5, "rooms": 1},
        ],
    ],
)
def test_bad_overbooking_rejected(sim: Simulation, changes):
    msg = _reject(sim, "set_overbooking", {"changes": changes})
    assert _example_runs(sim, msg).text.startswith("OK")


def test_set_overbooking_echoes(sim: Simulation):
    res = dispatch(
        sim, "set_overbooking", {"changes": [{"from_night": 5, "to_night": 7, "rooms": 2}]}
    )
    assert "nights 5-7: 2" in res.text and "nights 0-4: 0" in res.text
    assert sim.state.overbook[5:8] == [2, 2, 2]


def test_success_echoes_state(sim: Simulation):
    res = dispatch(sim, "set_headcount", {"department": "housekeeping", "approved": 12})
    d = sim.state.departments["housekeeping"]
    assert res.text.startswith("OK")
    for word in ("approved 12", f"filled {d.filled}", "pending"):
        assert word in res.text
    assert str(d.pending[0]) in res.text  # the start day of the hires
    res = dispatch(sim, "set_marketing_budget", {"daily_amount": 80})
    assert "₹80" in res.text and sim.state.marketing_budget == 80


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("set_headcount", {"department": "chefs", "approved": 3}),
        ("set_headcount", {"department": "housekeeping", "approved": -2}),
        ("set_headcount", {"department": "housekeeping", "approved": 10_000}),
        ("set_headcount", {"department": "housekeeping"}),
        ("set_marketing_budget", {"daily_amount": 1e9}),
        ("set_marketing_budget", {"daily_amount": -1}),
        ("set_marketing_budget", {"budget": 50}),
        ("get_forecast", "[1, 2]"),
        ("set_prices", "{changes: oops"),
        ("set_prices", {"changes": [{"from_night": 0, "to_night": 1, "bar": 6000}], "x": 1}),
    ],
)
def test_bad_decisions_rejected_with_a_working_example(sim: Simulation, tool, args):
    msg = _reject(sim, tool, args)
    assert len(msg) < 700
    _example_runs(sim, msg)


P = [{"from_night": 0, "to_night": 2, "bar": 6000}]


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("set_headcount", {"department": "housekeeping", "approved": True}),
        ("set_headcount", {"department": "housekeeping", "approved": False}),
        ("set_headcount", {"department": "housekeeping", "approved": "3"}),
        ("set_headcount", {"department": "housekeeping", "approved": 3.0}),
        ("set_marketing_budget", {"daily_amount": True}),
        ("set_marketing_budget", {"daily_amount": "80"}),
        ("set_prices", {"changes": [{"from_night": 0, "to_night": 2, "bar": True}]}),
        ("set_prices", {"changes": [{"from_night": 0, "to_night": 2, "bar": "120"}]}),
        ("set_prices", {"changes": [{"from_night": "0", "to_night": 2, "bar": 6000}]}),
        ("set_prices", {"changes": [{"from_night": True, "to_night": 2, "bar": 6000}]}),
        ("set_overbooking", {"changes": [{"from_night": 0, "to_night": 2, "rooms": True}]}),
        ("set_overbooking", {"changes": [{"from_night": 0, "to_night": 2, "rooms": "2"}]}),
        ("get_performance", {"days": True}),
        ("get_forecast", {"from_night": "0", "to_night": 3}),
    ],
)
def test_bools_and_numeric_strings_rejected(sim: Simulation, tool, args):
    """Lax coercion would turn `true` into 1 (releasing staff) and "120" into 120.0."""
    msg = _reject(sim, tool, args)
    _example_runs(sim, msg)


def test_ints_accepted_for_rupee_fields(sim: Simulation):
    assert dispatch(sim, "set_prices", {"changes": P}).text.startswith("OK")
    assert sim.state.bar[0] == 6000
    assert dispatch(sim, "set_marketing_budget", {"daily_amount": 80}).text.startswith("OK")


@pytest.mark.parametrize("tool", ["set_prices", "set_overbooking"])
def test_mixed_schema_and_value_errors_all_reported(sim: Simulation, tool):
    key, good, bad = ("bar", 5000, "cheap") if tool == "set_prices" else ("rooms", 1, "lots")
    changes = [
        {"from_night": 0, "to_night": 2, key: bad},  # schema: wrong type
        {"from_night": 5, "to_night": 3, key: good},  # value: reversed
        {"from_night": 6, "to_night": 7, key: good, "note": "x"},  # schema only: unknown key
        {"from_night": 8, "to_night": 9, key: good},  # fine
    ]
    msg = _reject(sim, tool, {"changes": changes})
    errors = msg.split(". Example: ")[0]
    assert "change 0:" in errors and "change 1:" in errors and "change 2:" in errors
    assert "after to_night" in errors and "note" in errors
    assert "change 3" not in errors
    assert _example_runs(sim, msg).text.startswith("OK")


def test_top_level_schema_error_with_value_errors(sim: Simulation):
    msg = _reject(
        sim, "set_prices", {"changes": [{"from_night": 3, "to_night": 1, "bar": 6000}], "x": 1}
    )
    assert "change 0:" in msg and "x: " in msg


def test_unknown_tool(sim: Simulation):
    msg = _reject(sim, "set_price", {})
    assert "set_prices" in msg
    _example_runs(sim, msg)


# ------------------------------------------------------------------ inbox


def _with_event(kind: str) -> tuple[Simulation, str]:
    sim = _sim("delhi_city_conference")
    for _ in range(sim.horizon - 1):
        for ev in sim.state.events:
            if ev.type == kind and ev.status == "open":
                return sim, ev.id
        sim.end_day()
    raise AssertionError(f"no {kind}")


def test_inbox_items_carry_a_ready_example():
    sim, eid = _with_event("group_request")
    text = dispatch(sim, "read_inbox", {}).text
    assert eid in text and '"tool": "respond_to_event"' in text and "accept" in text


def test_respond_to_group():
    sim, eid = _with_event("group_request")
    msg = _reject(sim, "respond_to_event", {"event_id": "E999", "option": "accept"})
    assert _example(msg)["args"]["event_id"] != "E999"
    msg = _reject(sim, "respond_to_event", {"event_id": eid, "option": "maybe"})
    assert _example_runs(sim, msg).text.startswith("OK")
    msg = _reject(sim, "respond_to_event", {"event_id": eid, "option": "counter"})
    assert "amount" in msg
    _example_runs(sim, msg)
    res = dispatch(sim, "respond_to_event", {"event_id": eid, "option": "decline"})
    assert res.text.startswith("OK") and "declined" in res.text
    msg = _reject(sim, "respond_to_event", {"event_id": eid, "option": "accept"})
    assert "declined" in msg


def test_respond_to_complaint_refund_needs_amount():
    sim, eid = _with_event("complaint")
    msg = _reject(sim, "respond_to_event", {"event_id": eid, "option": "refund"})
    assert "amount" in msg
    _example_runs(sim, msg)


# ------------------------------------------------------------------ facts and end_day


def test_hotel_facts_state_every_mechanic():
    sim = _sim()
    f = sim.view_hotel_facts()
    text = render_hotel_facts(f)
    low = text.lower()
    for phrase in (
        "automatic",  # scheduling, repairs, PM, backfill
        "fte",
        "six 8-hour shifts",
        "salaried",
        "a month",  # cost to company per FTE
        "service standard",
        "1.5x",
        "forecast",
        "locked at booking",
        "15 days",
        "at requisition",
        "26 working days' pay",
        "gst",
        "expire",
        "walk",
        "per guest-star",
    ):
        assert phrase in low, phrase
    assert rupees(f["terminal"]["guest_star_value"], paise=True) in text
    assert rupees(f["terminal"]["pm_visit_cost"], paise=True) in text
    for word in ("should", "recommend", "tip"):
        assert word not in low


def test_facts_state_the_cancellation_policy_and_the_walk_value():
    """Overbooking needs two facts a GM knows: guests cancel only up to the day before arrival
    (so earlier cancellations can be resold and a full house loses only its no-shows), and what a
    walked guest costs in the terminal value."""
    f = _sim().view_hotel_facts()
    text = render_hotel_facts(f)
    assert "until the day before arrival" in text and "resold" in text
    term = f["terminal"]
    per_walk = term["walk_weight"] * (term["reference_score"] - term["walk_score"])
    assert rupees(per_walk * term["guest_star_value"], paise=True) in text


def test_facts_state_wear_and_what_pm_restores():
    text = render_hotel_facts(_sim().view_hotel_facts()).lower()
    for phrase in ("wear with every occupied night", "restores", "breaks down more often"):
        assert phrase in text, phrase


def test_performance_reports_the_wash_by_days_out():
    sim = _sim("delhi_city_conference", history=True)
    text = dispatch(sim, "get_performance", {}).text
    assert "3d " in text and "1d " in text and "on the arrival day" in text


def test_briefing_prices_yesterdays_walks_in_terminal_value():
    sim = _sim("delhi_city_conference", history=True)
    dispatch(sim, "set_overbooking", {"changes": [{"from_night": 0, "to_night": 44, "rooms": 12}]})
    y: dict = {"walks": 0}
    while sim.state.day < sim.horizon and not y["walks"]:
        sim.end_day()
        y = sim.view_briefing()["yesterday"]
    assert y["walks"] > 0
    f = sim.view_hotel_facts()["terminal"]
    per_walk = f["walk_weight"] * (f["reference_score"] - f["walk_score"]) * f["guest_star_value"]
    assert y["walk_terminal_value"] == pytest.approx(-y["walks"] * per_walk, rel=1e-3)
    text = render_briefing(sim.view_briefing())
    assert "terminal guest value" in text


def test_end_day_is_the_envs_not_dispatched(sim: Simulation):
    """end_day is a control call HotelEnv.step runs itself (ignoring its arguments, so a day can
    always end); the registry keeps only its schema, and dispatch refuses it without effect."""
    with pytest.raises(ValueError, match="HotelEnv.step"):
        dispatch(sim, "end_day", None)
    assert sim.state.day == 0
    assert TOOLS["end_day"].handler is None


@pytest.mark.parametrize("tool", ORDER)
def test_dispatch_after_the_season_rejects_cleanly(tool: str) -> None:
    """Once the season is over every call is a plain rejection (no crash in the example builder,
    no example that cannot work)."""
    sim = _sim()
    while not sim.done:
        sim.end_day()
    args = {"changes": [{"from_night": 0, "to_night": 1, "bar": 5000, "rooms": 1}]}
    with pytest.raises(ToolError) as ei:
        dispatch(sim, tool, args)
    msg = str(ei.value)
    assert msg.startswith("REJECTED: nothing changed") and "season is over" in msg.lower()
    assert "Example" not in msg


def test_operations_text_uses_the_scenarios_pm_threshold():
    cfg = load_scenario("goa_boutique_offseason")
    cfg = cfg.model_copy(update={"params": cfg.params.model_copy(update={"pm_overdue_days": 60})})
    text = dispatch(Simulation(cfg, 0, with_history=False), "get_operations", {}).text
    assert "over 60 days since the last PM" in text


def test_inbox_example_declines_a_group_that_no_longer_fits():
    """The inbox's ready-to-copy example and the rejection example agree: 'decline' once the
    block cannot fit (it would be rejected), 'accept' while it fits."""
    sim = _sim()
    while not any(e.type == "group_request" and e.status == "open" for e in sim.state.events):
        sim.end_day()
    ev = next(e for e in sim.state.events if e.type == "group_request" and e.status == "open")
    shown = next(e for e in sim.view_inbox()["open"] if e["id"] == ev.id)
    assert shown["example"]["args"]["option"] == "accept"
    for r in sim.state.rooms:  # every room out of order: no block fits
        r.status = "out_of_order"
    shown = next(e for e in sim.view_inbox()["open"] if e["id"] == ev.id)
    assert shown["example"]["args"] == {"event_id": ev.id, "option": "decline"}
    with pytest.raises(ToolError) as ei:
        dispatch(sim, "respond_to_event", {"event_id": ev.id, "option": "accept"})
    assert '"option": "decline"' in str(ei.value)


def test_facts_state_gst_only_when_it_is_on() -> None:
    cfg = load_scenario("delhi_city_conference")
    off = cfg.params.model_copy(update={"gst_low": 0.0, "gst_high": 0.0})
    plain = Simulation(cfg.model_copy(update={"params": off}), 0).view_hotel_facts()
    assert "GST" not in render_hotel_facts(plain)
    f = Simulation(cfg, 0).view_hotel_facts()  # on by default
    assert f["tax"] == {"gst_threshold": 7500.0, "gst_at_or_below": 0.05, "gst_above": 0.18}
    text = render_hotel_facts(f)
    assert "GST: guests pay 5% on top of a night's tariff of ₹7,500 or less and 18%" in text
    assert "tariffs before GST" in text


def test_facts_state_coverage_floors_and_release_days() -> None:
    cfg = load_scenario("delhi_city_conference")
    bare = cfg.params.model_copy(
        update={
            "hk_floor_per_room": 0.0,
            "fd_floor_per_room": 0.0,
            "maint_floor_per_room": 0.0,
            "release_days": 5,
        }
    )
    text = render_hotel_facts(
        Simulation(cfg.model_copy(update={"params": bare}), 0).view_hotel_facts()
    )
    assert "Coverage work" not in text
    assert "5 working days' pay each" in text and "one FTE works six 8-hour shifts a week" in text
    params = cfg.params.model_copy(
        update={
            "hk_floor_per_room": 0.04,
            "fd_floor_per_room": 0.0,
            "maint_floor_per_room": 0.015,
            "release_days": 26,
        }
    )
    text = render_hotel_facts(
        Simulation(cfg.model_copy(update={"params": params}), 0).view_hotel_facts()
    )
    assert "4.8 housekeeping shifts" in text and "1.8 maintenance shifts" in text
    assert "0.0 front-desk shifts" in text and "26 working days' pay each" in text


def test_facts_state_the_repair_tiers() -> None:
    from hotel_rl_env.config import RepairTier

    cfg = load_scenario("delhi_city_conference")
    tiers = {
        "minor": RepairTier(share=0.6, hours=1.0, parts=400.0),
        "moderate": RepairTier(share=0.3, hours=3.0, parts=2500.0),
        "major": RepairTier(share=0.1, hours=24.0, parts=12000.0),
    }
    params = cfg.params.model_copy(update={"repair_tiers": tiers})
    f = Simulation(cfg.model_copy(update={"params": params}), 0).view_hotel_facts()
    assert f["costs"]["repair_tiers"]["moderate"] == {"share": 0.3, "hours": 3.0, "parts": 2500.0}
    text = render_hotel_facts(f)
    assert "minor 60%: 1 h, ₹400; moderate 30%: 3 h, ₹2,500; major 10%: 24 h, ₹12,000" in text
    assert "at most 8 h a day on one room" in text


def test_dates_appear_in_the_briefing_and_facts() -> None:
    import datetime

    cfg = load_scenario("delhi_city_conference")
    plain = Simulation(cfg.model_copy(update={"start_date": None}), 0)
    assert "Oct" not in render_briefing(plain.view_briefing()).splitlines()[0]
    sim = Simulation(cfg.model_copy(update={"start_date": datetime.date(2026, 10, 26)}), 0)
    assert render_briefing(sim.view_briefing()).startswith("Day 0 (Monday, 26 Oct 2026), ")
    assert "night 0 is a Monday (26 Oct 2026)." in render_hotel_facts(sim.view_hotel_facts())
