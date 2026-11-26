"""What a model is given each morning: the system prompt with
the hotel facts, then the agent's memory (the plan slot and dated notes) and the system-of-record
blocks: current settings, the change log, KPI history and the flash report. Also the logbook that
read_logbook returns. Shared by the chat env, `play` and the viewer, so all of them build exactly
the same context.

Every block states facts from the system of record, with no interpretation.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from hotel_rl_env.chat.memory import (
    LOGBOOK_MAX_CHARS,
    LOGBOOK_MAX_DAYS,
    MAX_NOTES,
    READ_LOGBOOK_USAGE,
    day_range,
    memory_block,
)
from hotel_rl_env.chat.prompt import CHANGE_LOG_DAYS, system_prompt
from hotel_rl_env.config import SEGMENTS
from hotel_rl_env.sim import guests
from hotel_rl_env.sim.checks import shown
from hotel_rl_env.sim.views import WEEKDAYS
from hotel_rl_env.tools import render_briefing
from hotel_rl_env.tools.render import headcount_text, money, pct, price, ranges

if TYPE_CHECKING:
    from hotel_rl_env.env import HotelEnv

KPI_DAYS = 7  # closed nights shown as daily KPI lines
# Size bounds: an agent's own call pattern must never blow up its next morning's context.
CHANGE_LOG_MAX_LINES = 120  # above an active agent's 65-90; the newest kept, the rest named
ARGS_MAX_CHARS = 240  # a decision's arguments as the change log and the logbook show them
REJECTION_MAX_CHARS = 240  # a rejected decision's errors, likewise
CONVERSIONS_PER_CALL = 4  # price-change conversions shown per set_prices call
# The morning context (system prompt with the facts, and the day's user message) stays under this
# whatever the agent did; tests/chat/test_context.py checks it on the worst repricing agent.
MAX_DAY_CONTEXT_CHARS = 60_000
WEEK = 7


# --------------------------------------------------------------------------- settings


def _night_runs(nights: dict[str, int]) -> str:
    """{'11': 10, '12': 10, '14': 8} -> 'nights 11-12: 10, night 14: 8' (runs of equal rooms)."""
    by_night = {int(n): r for n, r in nights.items()}
    lo, hi = min(by_night), max(by_night)
    values = [by_night.get(n) for n in range(hi + 1)]
    out = ranges(values, lo, lambda r: f": {r}")
    return ", ".join(x for x in out.split(", ") if not x.endswith(": None"))


def settings_block(env: HotelEnv) -> str:
    """Current settings: the BAR ladder compressed into night ranges from tonight,
    overbooking, approved / filled / pending headcount, the marketing budget and open
    commitments."""
    s = env.sim.view_settings()
    t = s["day"]
    diff = price(env.cfg.premium_differential)
    lines = [
        f"Current settings (day {t}):",
        f"BAR from tonight (premium = BAR + {diff}): "
        + ranges(s["bar"], t, lambda x: f" {price(x)}")
        + ".",
        "Overbooking from tonight: " + ranges(s["overbook"], t, lambda x: f": {x}") + ".",
    ]
    heads = []
    for dept, h in s["headcount"].items():
        heads.append(
            f"{dept} {headcount_text(h['approved'], h['filled'], h['pending_start_days'])}"
        )
    lines.append("Headcount (FTE): " + "; ".join(heads) + ".")
    lines.append(f"Marketing budget: {money(s['marketing_budget'])} per day.")
    if not s["group_blocks"]:
        lines.append("Open commitments: no group blocks with nights ahead.")
    else:
        lines.append("Open commitments (group blocks with nights ahead):")
        for g in s["group_blocks"]:
            kind = "contracted" if g["contracted"] else "accepted"
            if g["picked_up"] is not None:
                state = f"cut on day {g['cutoff_day']}, picked up {_night_runs(g['picked_up'])}"
            else:
                state = f"cut-off day {g['cutoff_day']}"
            lines.append(
                f"- {g['id']} ({kind}): {_night_runs(g['nights'])} rooms at "
                f"{price(g['rate'])}; {state}."
            )
    return "\n".join(lines)


# --------------------------------------------------------------------------- change log


def _span(a: int, b: int) -> str:
    return f"day {a}" if a == b else f"days {a} to {b}"


def _conversion(d: dict) -> str:
    sh = sum(v["shoppers"] for v in d.values())
    bk = sum(v["bookings"] for v in d.values())
    segs = ", ".join(f"{s} {d[s]['bookings']}/{d[s]['shoppers']}" for s in SEGMENTS)
    return f"{bk} of {sh} shoppers booked ({pct(bk / sh, 1) if sh else 'n/a'}; {segs})"


def _price_conversion(env: HotelEnv, entry: dict, day: int) -> str | None:
    """The affected nights' conversion since the change (request days day .. yesterday) against
    the same number of request days just before it. Those may reach before day 0: the
    bookings made before the season, which the line then says."""
    sim = env.sim
    t = sim.state.day
    k = t - day
    try:
        a, b = int(entry["from_night"]), int(entry["to_night"])
    except KeyError, TypeError, ValueError:
        return None
    if k < 1 or a > b:
        return None
    since = sim.view_conversion(a, b, day, t - 1)
    before = sim.view_conversion(a, b, day - k, day - 1)
    nights = f"night {a}" if a == b else f"nights {a}-{b}"
    pre = " (negative days are before the season)" if day - k < 0 else ""
    return (
        f"  {nights} conversion: since the change ({_span(day, t - 1)}): {_conversion(since)}; "
        f"the same span before ({_span(day - k, day - 1)}): {_conversion(before)}.{pre}"
    )


def _rejection(message: str) -> str:
    """The rejection's errors without the boilerplate and the corrected example."""
    text = message.removeprefix("REJECTED: nothing changed.").strip()
    return text.split(" Example: ")[0].rstrip(".")


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _args_text(args: object) -> str:
    try:
        text = json.dumps(args, separators=(", ", ": "), ensure_ascii=False)
    except TypeError, ValueError:  # the log records JSON (`record_args`); a guard, as text
        text = shown(args)
    return _clip(text, ARGS_MAX_CHARS)


def _decision_lines(env: HotelEnv, r: dict) -> list[str]:
    """One decision from `env.decision_log` as the change log shows it, with the conversion of
    the call's first `CONVERSIONS_PER_CALL` accepted price changes (long arguments and errors are
    shortened)."""
    tool = r["tool"] if r["tool"] is not None else "(no tool)"
    head = f"Day {r['day']}: {tool} {_args_text(r['args'])}"
    if not r["ok"]:
        return [f"{head} -> REJECTED: {_clip(_rejection(r['message']), REJECTION_MAX_CHARS)}."]
    if tool in ("set_prices", "set_overbooking"):
        lines = [f"{head} -> OK."]  # the resulting ladder is in the settings
    else:
        lines = [f"{head} -> {r['message']}"]
    if tool == "set_prices" and isinstance(r["args"], dict):
        entries = [e for e in r["args"].get("changes") or [] if isinstance(e, dict)]
        for entry in entries[:CONVERSIONS_PER_CALL]:
            conv = _price_conversion(env, entry, r["day"])
            if conv:
                lines.append(conv)
        if len(entries) > CONVERSIONS_PER_CALL:
            lines.append(f"  (and {len(entries) - CONVERSIONS_PER_CALL} more price changes)")
    return lines


def change_log_block(env: HotelEnv, days: int = CHANGE_LOG_DAYS) -> str:
    """The decisions of the last `days` days, OK or REJECTED, from `env.decision_log`; each
    accepted price change adds its nights' conversion before and after. At most
    `CHANGE_LOG_MAX_LINES` lines: the newest decisions are kept and the rest are named, since
    read_logbook shows them."""
    t = env.sim.state.day
    first = t - days
    rows = [r for r in env.decision_log if first <= r["day"] < t]
    lines = [f"Change log (decisions on days {max(first, 0)} to {t - 1}):" if t else "Change log:"]
    if not rows:
        lines.append("(none)")
    blocks = [_decision_lines(env, r) for r in rows]
    shown, used = len(blocks), 0
    for i in range(len(blocks) - 1, -1, -1):  # newest first, until the budget (less one line)
        if used + len(blocks[i]) > CHANGE_LOG_MAX_LINES - 1:
            break
        used += len(blocks[i])
        shown = i
    if shown:
        a, b = rows[0]["day"], rows[shown - 1]["day"]
        lines.append(
            f"({shown} earlier decisions, {_span(a, b)}, are not shown; read_logbook shows them)"
        )
    for block in blocks[shown:]:
        lines += block
    return "\n".join(lines)


def logbook_text(env: HotelEnv, from_day: int, to_day: int) -> str:
    """The system of record for days `from_day`..`to_day` (inclusive): each day's decisions as
    the change log shows them, then the night's KPI line and walks. Public information only: the
    agent's own actions and closed nights. One reply holds at most `LOGBOOK_MAX_DAYS` days and
    `LOGBOOK_MAX_CHARS` characters (always at least one day) and says where to ask again."""
    closed = {ns.day: ns for ns in env.sim.state.night_stats}
    body: list[str] = []
    size, last = 0, from_day
    for d in range(from_day, min(to_day, from_day + LOGBOOK_MAX_DAYS - 1) + 1):
        day = [f"Day {d} ({WEEKDAYS[env.cfg.weekday(d)][:3]}):"]
        rows = [r for r in env.decision_log if r["day"] == d]
        day += [f"  {x}" for r in rows for x in _decision_lines(env, r)] or ["  (no decisions)"]
        if d in closed:
            day.append(f"  Night {d} results: {_kpi(env, [d])}, walked {closed[d].walked}.")
        else:
            day.append("  (night not closed yet)")
        n = sum(len(x) + 1 for x in day)
        budget = LOGBOOK_MAX_CHARS - 300  # room for the header
        if body and size + n > budget:
            break
        if n > budget:  # one day too busy for a reply (a raised call cap): cut its decision lines
            day = _cut_day(day, budget)
            n = sum(len(x) + 1 for x in day)
        body += day
        size, last = size + n, d
    head = f"Logbook, days {from_day}-{last} (decisions, then the night's results; lookups are "
    head += "not logged)"
    if last < to_day:
        head += (
            f"; one reply holds at most {LOGBOOK_MAX_DAYS} days and {LOGBOOK_MAX_CHARS:,} "
            f"characters, so ask again from day {last + 1} for the rest"
        )
    return "\n".join([head + ":", *body])


def _cut_day(day: list[str], budget: int) -> list[str]:
    """A logbook day cut to `budget` characters: its heading, the decision lines that fit, a line
    naming how many are not shown, and the night's line."""
    head, lines, night = day[0], day[1:-1], day[-1]
    room = budget - len(head) - len(night) - 120
    kept: list[str] = []
    for x in lines:
        if room - len(x) - 1 < 0:
            break
        kept.append(x)
        room -= len(x) + 1
    note = f"  ({len(lines) - len(kept)} more decision lines of this day are not shown)"
    return [head, *kept, note, night]


def read_logbook(env: HotelEnv, args: object) -> tuple[str, bool]:
    """Apply one read_logbook call. Returns (reply, invalid)."""
    today = env.sim.state.day
    rng = day_range(args, None, today)
    if rng is None:
        return f"{READ_LOGBOOK_USAGE} (day {today}).", True
    return logbook_text(env, *rng), False


# --------------------------------------------------------------------------- KPI history


def _kpi(env: HotelEnv, nights: list[int]) -> str:
    """Occupancy, ADR against the comp rate, RevPAR, wages, profit and survey over `nights`."""
    st = env.sim.state
    stats = {ns.day: ns for ns in st.night_stats}
    ledgers = {led.day: led for led in st.ledger}
    rooms = env.cfg.total_rooms * len(nights)
    sold = sum(sum(stats[n].occupied.values()) for n in nights)
    revenue = sum(stats[n].room_revenue for n in nights)
    comp = sum(stats[n].comp_rate for n in nights) / len(nights)
    wages = sum(ledgers[n].lines.get("wages", 0.0) for n in nights)
    profit = sum(ledgers[n].profit for n in nights)
    adr = revenue / sold if sold else 0.0
    rows = [r for r in st.survey if r["day"] in set(nights)]
    means = guests.survey_means(rows)
    if means:
        survey = f"survey n={len(rows)}: " + ", ".join(f"{k} {v:.2f}" for k, v in means.items())
    else:
        survey = "survey n=0"
    return (
        f"occupancy {pct(sold / rooms if rooms else 0.0, 1)}, ADR {price(round(adr, 2))} vs comp "
        f"{price(round(comp, 2))}, RevPAR {price(round(revenue / rooms if rooms else 0.0, 2))}, "
        f"wages {money(wages)}, profit {money(profit)}, {survey}"
    )


def kpi_block(env: HotelEnv) -> str:
    """The last `KPI_DAYS` closed nights, one line each, then weekly rollups (nights 0-6, 7-13,
    ...) for the whole season so far."""
    closed = [ns.day for ns in env.sim.state.night_stats]
    lines = [f"KPI history (the last {KPI_DAYS} nights, then by week):"]
    if not closed:
        lines.append("(no night closed yet)")
        return "\n".join(lines)
    for n in closed[-KPI_DAYS:]:
        lines.append(f"Night {n} ({WEEKDAYS[env.cfg.weekday(n)][:3]}): {_kpi(env, [n])}.")
    last = closed[-1]
    for w in range(last // WEEK + 1):
        nights = [n for n in closed if n // WEEK == w]
        a, b = nights[0], nights[-1]
        partial = ", so far" if len(nights) < WEEK else ""
        lines.append(f"Week {w + 1} (nights {a}-{b}{partial}): {_kpi(env, nights)}.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- assembly


def build_day_messages(
    env: HotelEnv, notes: list[str], plan: str, max_notes: int = MAX_NOTES
) -> list[dict]:
    """A fresh day's conversation, built from the env on the morning of the day: the
    system prompt + hotel facts, then one user message with memory (plan, dated notes), the
    settings, the change log, KPI history and the flash report, in that order."""
    system = f"{system_prompt(max_notes)}\n\n{env.hotel_facts_text()}"
    user = "\n\n".join(
        [
            memory_block(notes, plan),
            settings_block(env),
            change_log_block(env),
            kpi_block(env),
            "Morning flash report:\n" + render_briefing(env.sim.view_briefing()),
        ]
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
