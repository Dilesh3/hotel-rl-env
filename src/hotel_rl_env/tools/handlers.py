"""One handler per tool, named after it, plus one example builder per tool.

A handler receives the validated argument model, calls the simulation and renders the result;
every success text starts "OK" and echoes the resulting state. The simulation raises
`DecisionError` before it mutates anything; `registry.dispatch` turns that (and every schema
error) into a "REJECTED: nothing changed" message whose example comes from `EXAMPLES[tool]`.

An example builder takes the raw arguments the agent sent (any JSON, not validated) and returns
corrected arguments that the simulation would accept now: ranges sorted and clipped to the nights
still open, values clamped to their bounds, overlapping entries trimmed, unknown values replaced by
the current setting. It never draws randomness and never mutates anything.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from hotel_rl_env.config import DEPARTMENTS
from hotel_rl_env.sim.checks import (
    DecisionError,
    finite_number,
    headcount_max,
    marketing_max,
    overbook_cap,
    price_bounds,
    shown,
)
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
from hotel_rl_env.tools.base import ToolResult, ok
from hotel_rl_env.tools.render import (
    headcount_text,
    money,
    price,
    ranges,
    render_forecast,
    render_inbox,
    render_operations,
    render_performance,
)

if TYPE_CHECKING:
    from hotel_rl_env.sim.engine import Simulation

FORECAST_DEFAULT_NIGHTS = 14  # get_forecast with no to_night: from_night + 13
EXAMPLE_NIGHTS = 7  # the span of a made-up example range when the agent gave none


# ------------------------------------------------------------------ lookups


def _forecast_range(sim: Simulation, a: int | None, b: int | None) -> tuple[int, int]:
    first = sim.state.day if a is None else a
    last = first + FORECAST_DEFAULT_NIGHTS - 1 if b is None else b
    if b is None:
        last = min(last, sim.horizon - 1)
    return first, last


def get_forecast(sim: Simulation, a: GetForecastArgs) -> ToolResult:
    d = sim.view_forecast(*_forecast_range(sim, a.from_night, a.to_night))
    return ToolResult(render_forecast(d), d)


def get_performance(sim: Simulation, a: GetPerformanceArgs) -> ToolResult:
    d = sim.view_performance(a.days)
    return ToolResult(render_performance(d), d)


def get_operations(sim: Simulation, a: NoArgs) -> ToolResult:
    d = sim.view_operations()
    return ToolResult(render_operations(d), d)


def read_inbox(sim: Simulation, a: NoArgs) -> ToolResult:
    d = sim.view_inbox()
    return ToolResult(render_inbox(d), d)


# ------------------------------------------------------------------ decisions


def set_prices(sim: Simulation, a: SetPricesArgs) -> ToolResult:
    out = sim.set_prices([c.model_dump() for c in a.changes])
    done = "; ".join(
        f"nights {c['from_night']}-{c['to_night']} {price(c['bar'])} (premium "
        f"{price(c['premium'])})"
        for c in out["changes"]
    )
    ladder = ranges(sim.state.bar, sim.state.day, lambda x: f" {price(x)}")
    diff = price(sim.cfg.premium_differential)
    return ok(
        f"OK: BAR set for {done}. BAR now, from tonight (premium = BAR + {diff}): {ladder}.",
        **out,
    )


def set_overbooking(sim: Simulation, a: SetOverbookingArgs) -> ToolResult:
    out = sim.set_overbooking([c.model_dump() for c in a.changes])
    done = "; ".join(
        f"nights {c['from_night']}-{c['to_night']}: {c['rooms']}" for c in out["changes"]
    )
    now = ranges(sim.state.overbook, sim.state.day, lambda x: f": {x}")
    return ok(f"OK: overbooking set for {done}. Overbooking now, from tonight: {now}.", **out)


def set_headcount(sim: Simulation, a: SetHeadcountArgs) -> ToolResult:
    out = sim.set_headcount(a.department, a.approved)
    parts = []
    if out["requisitions"]:
        parts.append(
            f"{out['requisitions']} requisition(s) opened, recruiting {money(out['recruiting'])}"
        )
    if out["cancelled"]:
        parts.append(f"{out['cancelled']} pending hire(s) cancelled (recruiting sunk)")
    if out["released"]:
        parts.append(f"{out['released']} released, release pay {money(out['severance'])}")
    change = ("; " + "; ".join(parts)) if parts else "; no change in staff or hires"
    return ok(
        f"OK: {a.department} "
        f"{headcount_text(out['approved'], out['filled'], out['pending'])}{change}.",
        **out,
    )


def set_marketing_budget(sim: Simulation, a: SetMarketingBudgetArgs) -> ToolResult:
    out = sim.set_marketing_budget(a.daily_amount)
    return ok(
        f"OK: marketing budget now {money(out['daily_amount'])} per day, spent every day from "
        "today on.",
        **out,
    )


def respond_to_event(sim: Simulation, a: RespondToEventArgs) -> ToolResult:
    ev = next((e for e in sim.state.events if e.id == a.event_id), None)
    if ev is None:
        open_ids = ", ".join(e.id for e in sim.awaiting()) or "none"
        raise DecisionError(f"no inbox item {a.event_id!r}; open items: {open_ids}")
    out = sim.respond_to_event(a.event_id, a.option, a.amount)
    # The simulation stores the amount on the event only when the option used it (refund,
    # counter), so an amount sent with e.g. "accept" is not echoed as if it mattered.
    amount = f" {money(a.amount)}" if a.amount is not None and ev.amount is not None else ""
    return ok(
        f"OK: {ev.id} ({ev.type}) answered '{a.option}'{amount}; status {out['status']}. "
        f"{out['message']}",
        **out,
    )


def _num(x: object) -> float | None:
    return finite_number(x)


def _int(x: object) -> int | None:
    v = _num(x)
    return None if v is None else round(v)


def _obj(raw: object) -> dict[str, Any]:
    return raw if isinstance(raw, dict) else {}


def _clamp(x: float, lo: float, hi: float) -> float:
    return min(max(x, lo), hi)


def _fix_range(sim: Simulation, a: object, b: object, kept: list[tuple[int, int]]):
    """A night range from the agent's values, sorted, clipped to the open nights and trimmed so it
    overlaps none of `kept`; None if nothing is left."""
    first, last = sim.state.day, sim.horizon - 1
    x, y = _int(a), _int(b)
    if x is None and y is None:
        x = y = first
    x = y if x is None else x
    y = x if y is None else y
    assert x is not None and y is not None
    x, y = max(min(x, y), first), min(max(x, y), last)
    for c, d in sorted(kept):
        if c <= x <= d:
            x = d + 1
    for c, _d in sorted(kept):
        if x < c <= y:
            y = c - 1
            break
    return (x, y) if x <= y else None


def _fix_batch(
    sim: Simulation, raw: object, key: str, fix: Callable[[object, int], float | int]
) -> dict[str, Any]:
    entries = _obj(raw).get("changes")
    kept: list[tuple[int, int]] = []
    out: list[dict[str, Any]] = []
    for e in entries if isinstance(entries, list) else []:
        e = _obj(e)
        r = _fix_range(sim, e.get("from_night"), e.get("to_night"), kept)
        if r is None:
            continue
        kept.append(r)
        out.append({"from_night": r[0], "to_night": r[1], key: fix(e.get(key), r[0])})
    if not out:
        a = sim.state.day
        b = min(a + EXAMPLE_NIGHTS - 1, sim.horizon - 1)
        out = [{"from_night": a, "to_night": b, key: fix(None, a)}]
    return {"changes": out}


def example_set_prices(sim: Simulation, raw: object) -> dict[str, Any]:
    lo, hi = price_bounds(sim.cfg)

    def fix(v: object, night: int) -> float:
        x = _num(v)
        bar = sim.state.bar[night] if x is None else _clamp(x, lo, hi)
        bar = round(bar, 2)
        return int(bar) if bar.is_integer() else bar

    return _fix_batch(sim, raw, "bar", fix)


def example_set_overbooking(sim: Simulation, raw: object) -> dict[str, Any]:
    cap = overbook_cap(sim.cfg)

    def fix(v: object, night: int) -> int:
        x = _int(v)
        return sim.state.overbook[night] if x is None else int(_clamp(x, 0, cap))

    return _fix_batch(sim, raw, "rooms", fix)


def example_set_headcount(sim: Simulation, raw: object) -> dict[str, Any]:
    r = _obj(raw)
    dept = r.get("department")
    if dept not in DEPARTMENTS:
        close = difflib.get_close_matches(
            dept if isinstance(dept, str) else shown(dept), DEPARTMENTS, n=1, cutoff=0.0
        )
        dept = close[0] if close else DEPARTMENTS[0]
    n = _int(r.get("approved"))
    current = sim.state.departments[dept].approved
    return {
        "department": dept,
        "approved": current if n is None else int(_clamp(n, 0, headcount_max(sim.cfg))),
    }


def example_set_marketing_budget(sim: Simulation, raw: object) -> dict[str, Any]:
    x = _num(_obj(raw).get("daily_amount"))
    v = sim.state.marketing_budget if x is None else _clamp(x, 0.0, marketing_max(sim.cfg))
    v = round(v, 2)
    return {"daily_amount": int(v) if v.is_integer() else v}


def example_get_forecast(sim: Simulation, raw: object) -> dict[str, Any]:
    r = _obj(raw)
    a, b = _int(r.get("from_night")), _int(r.get("to_night"))
    if a is not None and b is not None and a > b:
        a, b = b, a
    first, last = sim.state.day, sim.horizon - 1
    x = first if a is None else int(_clamp(a, first, last))
    y = min(x + FORECAST_DEFAULT_NIGHTS - 1, last) if b is None else int(_clamp(b, x, last))
    return {"from_night": x, "to_night": y}


def example_get_performance(sim: Simulation, raw: object) -> dict[str, Any]:
    n = _int(_obj(raw).get("days"))
    return {"days": 7 if n is None or n < 1 else n}


def example_respond_to_event(sim: Simulation, raw: object) -> dict[str, Any] | None:
    """None when no item is awaiting an answer (dispatch then points at read_inbox)."""
    r = _obj(raw)
    awaiting = sim.awaiting()
    ev = next((e for e in awaiting if e.id == r.get("event_id")), None)
    if ev is None:
        return sim.event_example(awaiting[0]) if awaiting else None
    option, amount = r.get("option"), _num(r.get("amount"))
    if ev.type == "complaint" and option == "refund" and amount is not None:
        cap = float(ev.params["stay_value"])
        return {"event_id": ev.id, "option": "refund", "amount": round(_clamp(amount, 1, cap), 2)}
    if option == "decline" and ev.type == "group_request":
        return {"event_id": ev.id, "option": "decline"}
    return sim.event_example(ev)


def example_no_args(sim: Simulation, raw: object) -> dict[str, Any]:
    return {}


EXAMPLES: dict[str, Callable[[Simulation, object], dict[str, Any] | None]] = {
    "get_forecast": example_get_forecast,
    "get_performance": example_get_performance,
    "get_operations": example_no_args,
    "read_inbox": example_no_args,
    "set_prices": example_set_prices,
    "set_overbooking": example_set_overbooking,
    "set_headcount": example_set_headcount,
    "set_marketing_budget": example_set_marketing_budget,
    "respond_to_event": example_respond_to_event,
    "end_day": example_no_args,
}
