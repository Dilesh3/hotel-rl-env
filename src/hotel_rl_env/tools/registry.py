"""The tool table, its OpenAI-style JSON schemas, and dispatch.

This is the only translation layer between JSON tool calls and simulation methods. Every failure
(unknown tool, bad JSON, schema violation, a value the simulation rejects) becomes a `ToolError`
whose message starts "REJECTED: nothing changed", gives one error per bad entry, and ends with a
corrected example call that the simulation would accept now.
"""

from __future__ import annotations

import difflib
import json
from typing import TYPE_CHECKING

from pydantic import BaseModel, ValidationError

from hotel_rl_env.sim.checks import DecisionError
from hotel_rl_env.tools import handlers
from hotel_rl_env.tools.args import (
    GetForecastArgs,
    GetPerformanceArgs,
    NoArgs,
    RespondToEventArgs,
    SetHeadcountArgs,
    SetMarketingBudgetArgs,
    SetOverbookingArgs,
    SetPricesArgs,
)
from hotel_rl_env.tools.base import ToolError, ToolResult, ToolSpec
from hotel_rl_env.tools.json_args import parse_json_args
from hotel_rl_env.tools.render import call_json

if TYPE_CHECKING:
    from hotel_rl_env.sim.engine import Simulation

REJECTED = "REJECTED: nothing changed"
BATCH_TOOLS = ("set_prices", "set_overbooking")

SPECS: list[ToolSpec] = [
    ToolSpec(
        "get_forecast",
        "Per night (default: the next 14 nights): BAR and premium price; comp-set median rate and "
        "how many comps are sold out; on the books by segment and group blocks; pickup over the "
        "last 1 and 7 days; the same night last year (occupancy, ADR); the unconstrained demand "
        "forecast and its typical error (at the starting marketing budget; independent of our "
        "prices and of marketing changes); the overbooking limit.",
        GetForecastArgs,
        "lookup",
        handlers.get_forecast,
    ),
    ToolSpec(
        "get_performance",
        "Past nights: occupancy, ADR, RevPAR; comp occupancy and MPI/ARI/RGI (a week behind); "
        "revenue and cost lines; shoppers, bookings and conversion by segment; cancellations, "
        "no-shows and walks; survey averages. Also last season's report: booking curve, "
        "cancellation and no-show rates by segment and lead, late wash, group wash, marketing "
        "spend.",
        GetPerformanceArgs,
        "lookup",
        handlers.get_performance,
    ),
    ToolSpec(
        "get_operations",
        "Per department: approved, filled and pending headcount (with start days), need over the "
        "next 21 nights from on the books plus the forecast, premium hours (overtime, agency, "
        "contractors) in the last 7 days. Rooms: out of order with expected return, open work "
        "orders, PM overdue.",
        NoArgs,
        "lookup",
        handlers.get_operations,
    ),
    ToolSpec(
        "read_inbox",
        "Open inbox items (group requests, complaints) with their options, answer-by day and a "
        "ready-to-copy example call; recent market news.",
        NoArgs,
        "lookup",
        handlers.read_inbox,
    ),
    ToolSpec(
        "set_prices",
        "Set the BAR (standard room rate; premium = BAR + the differential) for night ranges, "
        'e.g. {"changes": [{"from_night": 3, "to_night": 9, "bar": 6500}]}. A guest\'s '
        "rate is locked at booking. All or nothing.",
        SetPricesArgs,
        "decision",
        handlers.set_prices,
    ),
    ToolSpec(
        "set_overbooking",
        "Set the hotel-wide overbooking limit (rooms sold beyond the rooms in service) for night "
        'ranges, e.g. {"changes": [{"from_night": 3, "to_night": 9, "rooms": 2}]}. '
        "All or nothing.",
        SetOverbookingArgs,
        "decision",
        handlers.set_overbooking,
    ),
    ToolSpec(
        "set_headcount",
        "Set a department's approved headcount in FTE, a standing target: HR opens requisitions "
        "(hires start after the hire lead) or cancels pending hires and then releases staff.",
        SetHeadcountArgs,
        "decision",
        handlers.set_headcount,
    ),
    ToolSpec(
        "set_marketing_budget",
        "Set the daily marketing budget in rupees, spent every day from today on.",
        SetMarketingBudgetArgs,
        "decision",
        handlers.set_marketing_budget,
    ),
    ToolSpec(
        "respond_to_event",
        "Answer an open inbox item with one of its options; amount is the refund, or the counter "
        "rate per room-night. Unanswered items take their default when they expire.",
        RespondToEventArgs,
        "decision",
        handlers.respond_to_event,
    ),
    ToolSpec(
        "end_day",
        "Finish today: the night is simulated and tomorrow's flash report is returned.",
        NoArgs,
        "control",
        None,  # HotelEnv.step runs end_day itself: it must always end the day
    ),
]
TOOLS: dict[str, ToolSpec] = {s.name: s for s in SPECS}


def _clean_schema(node: object, defs: dict) -> object:
    """Inline $refs, drop `title` keys and collapse `X | None` to X (small models choke on them)."""
    if isinstance(node, list):
        return [_clean_schema(v, defs) for v in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        target = defs[node["$ref"].rsplit("/", 1)[-1]]
        rest = {k: v for k, v in node.items() if k != "$ref"}
        return _clean_schema({**target, **rest}, defs)
    out: dict = {}
    for k, v in node.items():
        if k in ("title", "$defs") or (k == "default" and v is None):
            continue
        if k == "properties":
            out[k] = {name: _clean_schema(sub, defs) for name, sub in v.items()}
        else:
            out[k] = _clean_schema(v, defs)
    branches = out.get("anyOf")
    if isinstance(branches, list):
        non_null = [b for b in branches if b != {"type": "null"}]
        if len(non_null) == 1 and len(branches) == 2:
            del out["anyOf"]
            out = {**non_null[0], **out}
    return out


def _parameters(model: type[BaseModel]) -> dict:
    if not model.model_fields:
        return {"type": "object", "properties": {}}
    raw = model.model_json_schema()
    params = _clean_schema(raw, raw.get("$defs", {}))
    assert isinstance(params, dict)
    return params


def openai_tool_schemas() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": _parameters(t.args_model),
            },
        }
        for t in TOOLS.values()
    ]


def _condense(err: ValidationError) -> list[str]:
    out = []
    for e in err.errors():
        field = ".".join(str(p) for p in e["loc"]) or "args"
        out.append(f"{field}: {e['msg']}")
    return out


def _batch_errors(sim: Simulation, name: str, raw: dict, err: ValidationError) -> list[str]:
    """Schema and value errors of a batch together, one per bad entry.

    The simulation's validation (`check_prices` / `check_overbooking`, which change nothing)
    judges every entry's values; the schema errors are kept for the entries it finds no fault in
    (e.g. an unknown key in an entry) and for the arguments outside `changes`."""
    check = sim.check_prices if name == "set_prices" else sim.check_overbooking
    try:
        check(raw.get("changes"))
        sim_errors: list[str] = []
    except DecisionError as e:
        sim_errors = e.errors or [e.message]
    faulted = {m.split(":", 1)[0] for m in sim_errors if m.startswith("change ")}
    out: list[str] = []
    for e in err.errors():
        loc = e["loc"]
        if len(loc) >= 2 and loc[0] == "changes" and isinstance(loc[1], int):
            if f"change {loc[1]}" in faulted:
                continue
            field = ".".join(str(p) for p in loc[2:]) or "entry"
            out.append(f"change {loc[1]}: {field}: {e['msg']}")
        elif loc and loc[0] == "changes" and sim_errors:
            continue  # `changes` itself is malformed; the simulation says how
        else:
            out.append(f"{'.'.join(str(p) for p in loc) or 'args'}: {e['msg']}")
    return sim_errors + out


def rejection(sim: Simulation, name: str, raw: object, errors: list[str]) -> ToolError:
    """The REJECTED error for tool `name`: the errors, then a corrected example call."""
    text = "; ".join(e.rstrip(".") for e in errors if e) or "invalid call"
    ex_tool, ex_args = name, handlers.EXAMPLES[name](sim, raw)
    if ex_args is None:  # nothing to answer: point at the inbox
        ex_tool, ex_args = "read_inbox", {}
    return ToolError(f"{REJECTED}. {text}. Example: {call_json(ex_tool, ex_args)}")


def unknown_tool(sim: Simulation, name: object) -> ToolError:
    close = difflib.get_close_matches(str(name), list(TOOLS), n=1, cutoff=0.6)
    target = close[0] if close else "read_inbox"
    err = rejection(sim, target, {}, [f"unknown tool {name!r}; valid: {', '.join(TOOLS)}"])
    return err


def _parse_args(sim: Simulation, name: str, args: object) -> dict:
    try:
        args = parse_json_args(args)
    except json.JSONDecodeError as e:
        raise rejection(sim, name, {}, [f"arguments are not valid JSON ({e.msg})"]) from None
    except ValueError as e:  # NaN, Infinity, an out-of-range number, too many digits
        raise rejection(sim, name, {}, [f"arguments are not valid JSON ({e})"]) from None
    if not isinstance(args, dict):
        raise rejection(
            sim, name, {}, [f"arguments must be a JSON object, got {type(args).__name__}"]
        )
    return args


def dispatch(sim: Simulation, name: str, args: object = None) -> ToolResult:
    """Validate and run one tool call. `args` may be a dict, a JSON string, None or ""."""
    if sim.done:  # no call can work, so no example either (the builders index tonight's night)
        raise ToolError(f"{REJECTED}. The season is over.")
    if name not in TOOLS:
        raise unknown_tool(sim, name)
    spec = TOOLS[name]
    if spec.handler is None:
        raise ValueError(f"{name} is run by HotelEnv.step, not dispatched")
    raw = _parse_args(sim, name, args)
    try:
        parsed = spec.args_model.model_validate(raw)
    except ValidationError as e:
        errors = _batch_errors(sim, name, raw, e) if name in BATCH_TOOLS else _condense(e)
        raise rejection(sim, name, raw, errors) from None
    try:
        return spec.handler(sim, parsed)
    except DecisionError as e:
        raise rejection(sim, name, raw, e.errors or [e.message]) from None
