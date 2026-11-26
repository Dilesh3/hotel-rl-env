"""The daily context: settings, change log with conversion, KPI history, dated notes and
the plan slot, assembled in a fixed order."""

from __future__ import annotations

import pytest

from hotel_rl_env.chat.context import (
    MAX_DAY_CONTEXT_CHARS,
    build_day_messages,
    change_log_block,
    kpi_block,
    read_logbook,
    settings_block,
)
from hotel_rl_env.chat.memory import (
    LOGBOOK_MAX_CHARS,
    LOGBOOK_MAX_DAYS,
    MEMORY_TOOLS,
    Memory,
    memory_tool_schemas,
)
from hotel_rl_env.chat.prompt import system_prompt
from hotel_rl_env.currency import rupees
from hotel_rl_env.env import HotelEnv
from hotel_rl_env.tools import render_briefing

SCEN = "goa_boutique_offseason"


@pytest.fixture
def env() -> HotelEnv:
    e = HotelEnv(SCEN)
    e.reset(seed=0)
    return e


def _end(env: HotelEnv, n: int = 1) -> None:
    for _ in range(n):
        env.step({"tool": "end_day"})


def _prices(*changes: tuple[int, int, float]) -> dict:
    return {
        "tool": "set_prices",
        "args": {"changes": [{"from_night": a, "to_night": b, "bar": p} for a, b, p in changes]},
    }


# --------------------------------------------------------------------------- settings


def test_settings_block_compresses_a_price_batch_into_ranges(env: HotelEnv) -> None:
    env.step(_prices((0, 4, 5500), (5, 9, 6000)))
    env.step({"tool": "set_marketing_budget", "args": {"daily_amount": 210}})
    text = settings_block(env)
    assert text.startswith("Current settings")
    assert "nights 0-4 ₹5,500, nights 5-9 ₹6,000, " in text
    assert f"premium = BAR + {rupees(env.cfg.premium_differential)}" in text
    assert "Overbooking from tonight: nights 0-44: 0." in text
    assert "Marketing budget: ₹210 per day." in text
    for dept, d in env.sim.view_settings()["headcount"].items():
        assert f"{dept} approved {d['approved']}, filled {d['filled']}" in text
    _end(env, 2)  # the ladder is shown from tonight on
    assert "nights 2-4 ₹5,500, nights 5-9 ₹6,000, " in settings_block(env)


def test_settings_block_lists_pending_hires_and_group_blocks(env: HotelEnv) -> None:
    hk = env.sim.view_settings()["headcount"]["housekeeping"]["approved"]
    env.step({"tool": "set_headcount", "args": {"department": "housekeeping", "approved": hk + 2}})
    text = settings_block(env)
    start = env.sim.view_settings()["headcount"]["housekeeping"]["pending_start_days"]
    assert len(start) == 2
    assert f"pending 2 (start days {start[0]}, {start[1]})" in text
    blocks = env.sim.view_settings()["group_blocks"]
    if blocks:
        assert blocks[0]["id"] in text
    else:
        assert "Open commitments: no group blocks" in text


# --------------------------------------------------------------------------- change log


def test_change_log_marks_a_rejected_call_from_yesterday(env: HotelEnv) -> None:
    env.step(_prices((0, 4, 99999)))
    env.step({"tool": "set_marketing_budget", "args": {"daily_amount": 150}})
    _end(env)
    text = change_log_block(env)
    lines = text.splitlines()
    assert lines[0].startswith("Change log")
    rej = next(x for x in lines if "set_prices" in x)
    assert rej.startswith("Day 0: set_prices") and "REJECTED" in rej
    assert "Example:" not in rej  # the corrected example is noise once the day has passed
    ok = next(x for x in lines if "set_marketing_budget" in x)
    assert ok.startswith("Day 0: set_marketing_budget") and "OK" in ok


def test_change_log_keeps_ten_days(env: HotelEnv) -> None:
    env.step({"tool": "set_marketing_budget", "args": {"daily_amount": 150}})
    _end(env, 10)
    assert "Day 0: set_marketing_budget" in change_log_block(env)
    _end(env)
    text = change_log_block(env)
    assert "set_marketing_budget" not in text and "none" in text


def _conv_text(d: dict) -> str:
    sh = sum(v["shoppers"] for v in d.values())
    bk = sum(v["bookings"] for v in d.values())
    return f"{bk} of {sh} shoppers booked"


def test_change_log_conversion_matches_view_conversion(env: HotelEnv) -> None:
    _end(env, 2)
    env.step(_prices((5, 10, 5000), (12, 14, 6500)))
    _end(env, 3)  # morning of day 5: the change has had days 2-4
    text = change_log_block(env)
    sim = env.sim
    since = sim.view_conversion(5, 10, 2, 4)
    before = sim.view_conversion(5, 10, -1, 1)
    line = next(x for x in text.splitlines() if "nights 5-10" in x and "conversion" in x)
    assert f"since the change (days 2 to 4): {_conv_text(since)}" in line
    assert f"the same span before (days -1 to 1): {_conv_text(before)}" in line
    for seg, v in since.items():
        assert f"{seg} {v['bookings']}/{v['shoppers']}" in line
    line2 = next(x for x in text.splitlines() if "nights 12-14" in x and "conversion" in x)
    assert _conv_text(sim.view_conversion(12, 14, 2, 4)) in line2


def test_change_log_has_no_conversion_for_a_rejected_price_change(env: HotelEnv) -> None:
    env.step(_prices((5, 10, 99999)))
    _end(env, 2)
    assert "conversion" not in change_log_block(env)


# --------------------------------------------------------------------------- KPI


def test_kpi_block_has_seven_daily_lines_and_weekly_rollups(env: HotelEnv) -> None:
    assert "no night closed yet" in kpi_block(env)
    _end(env, 9)
    text = kpi_block(env)
    daily = [x for x in text.splitlines() if x.startswith("Night ")]
    assert [x.split()[1] for x in daily] == [str(n) for n in range(2, 9)]
    ns = env.sim.state.night_stats[8]
    led = env.sim.state.ledger[8]
    occ = sum(ns.occupied.values()) / env.cfg.total_rooms
    assert f"occupancy {100 * occ:.1f}%" in daily[-1]
    assert "comp ₹" in daily[-1] and "RevPAR ₹" in daily[-1]
    assert "wages ₹" in daily[-1] and "profit " in daily[-1] and "survey" in daily[-1]
    assert f"{led.lines.get('wages', 0.0):,.0f}" in daily[-1]
    weekly = [x for x in text.splitlines() if x.startswith("Week ")]
    assert weekly[0].startswith("Week 1 (nights 0-6)")
    assert weekly[1].startswith("Week 2 (nights 7-8, so far)")


# --------------------------------------------------------------------------- memory


def test_note_schema_has_a_slot() -> None:
    params = memory_tool_schemas()[0]["function"]["parameters"]
    assert params["properties"]["slot"]["enum"] == ["note", "plan"]
    assert params["required"] == ["text"]


def test_memory_stamps_notes_and_keeps_the_plan() -> None:
    m = Memory()
    assert m.write(0, {"text": "plan A", "slot": "plan"}) == ("Plan saved.", False)
    assert m.write(0, {"text": "  first  "}) == ("Noted.", False)
    m.write(3, {"text": "second", "slot": "note"})
    assert m.plan == "Day 0: plan A"
    assert m.notes == ["Day 0: first", "Day 3: second"]
    m.write(4, {"text": "plan B", "slot": "plan"})
    assert m.plan == "Day 4: plan B"
    for bad in ({"text": ""}, {"text": "x", "slot": "diary"}, {"slot": "plan"}, "nope", None):
        msg, invalid = m.write(5, bad)
        assert invalid and "write_note needs" in msg
    assert m.plan == "Day 4: plan B" and len(m.notes) == 2


def test_memory_keeps_the_most_recent_notes() -> None:
    m = Memory(max_notes=2)
    for i in range(4):
        m.write(i, {"text": f"n{i}"})
    assert m.notes == ["Day 2: n2", "Day 3: n3"]


def test_memory_keeps_every_note_for_read_notes() -> None:
    m = Memory()
    m.write(0, {"text": "plan A", "slot": "plan"})
    for i in range(7):
        m.write(i, {"text": f"n{i}"})
    assert len(m.notes) == 5 and len(m.all_notes) == 7
    text, invalid = m.read({})
    assert not invalid
    assert all(f"Day {i}: n{i}" in text for i in range(7)) and "Day 0: plan A" in text
    text, invalid = m.read({"from_day": 3, "to_day": 4})
    assert not invalid and "Day 3: n3" in text and "Day 4: n4" in text
    assert "Day 2: n2" not in text and "Day 5: n5" not in text


@pytest.mark.parametrize(
    "bad",
    [{"from_day": 5, "to_day": 2}, {"from_day": -1}, {"from_day": "x"}, {"to_day": True}, "x"],
)
def test_read_notes_bad_args(bad: object) -> None:
    text, invalid = Memory().read(bad)
    assert invalid and "read_notes takes" in text


def test_logbook_lists_decisions_and_nightly_results(env: HotelEnv) -> None:
    env.step(_prices((0, 4, 99999)))
    env.step({"tool": "set_marketing_budget", "args": {"daily_amount": 150}})
    _end(env, 3)
    env.step({"tool": "get_forecast", "args": {}})
    calls, lookups = env.tool_calls_today, env.lookups_today
    text, invalid = read_logbook(env, {"from_day": 0, "to_day": 3})
    assert not invalid
    assert (env.tool_calls_today, env.lookups_today) == (calls, lookups)  # costs no call
    day0 = text[text.index("Day 0") : text.index("Day 1")]
    assert "set_prices" in day0 and "REJECTED" in day0 and "set_marketing_budget" in day0
    assert sum(f"Night {n} results: occupancy" in text for n in range(3)) == 3
    assert "Day 3" in text and "(night not closed yet)" in text
    assert "lookups are not logged" in text


@pytest.mark.parametrize(
    "bad", [{"from_day": 2, "to_day": 1}, {"from_day": -1}, {"from_day": 9}, {"from_day": 1.5}, {}]
)
def test_read_logbook_bad_args(env: HotelEnv, bad: object) -> None:
    _end(env, 2)
    text, invalid = read_logbook(env, bad)
    assert invalid and "read_logbook takes" in text


def test_read_logbook_caps_the_range(env: HotelEnv) -> None:
    _end(env, LOGBOOK_MAX_DAYS + 3)
    text, invalid = read_logbook(env, {"from_day": 0})
    assert not invalid
    assert f"Day {LOGBOOK_MAX_DAYS - 1} " in text and f"Day {LOGBOOK_MAX_DAYS} " not in text
    assert f"ask again from day {LOGBOOK_MAX_DAYS} " in text


def test_memory_tool_schemas() -> None:
    names = [s["function"]["name"] for s in memory_tool_schemas()]
    assert names == list(MEMORY_TOOLS) == ["write_note", "read_notes", "read_logbook"]
    assert "read_notes" in system_prompt() and "read_logbook" in system_prompt()


# --------------------------------------------------------------------------- assembly


def test_day_messages_order(env: HotelEnv) -> None:
    env.step(_prices((3, 6, 5000)))
    _end(env, 2)
    msgs = build_day_messages(env, ["Day 1: note A"], "Day 0: plan P")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == f"{system_prompt()}\n\n{env.hotel_facts_text()}"
    user = msgs[1]["content"]
    keys = [
        "Day 0: plan P",
        "Day 1: note A",
        "Current settings",
        "Change log",
        "KPI history",
        "Day 2 (",
    ]
    idx = [user.index(k) for k in keys]
    assert idx == sorted(idx)
    assert user.endswith(render_briefing(env.sim.view_briefing()))
    assert "Hotel facts:" not in user


def test_day_messages_without_memory(env: HotelEnv) -> None:
    user = build_day_messages(env, [], "")[1]["content"]
    assert "Your plan: (none" in user and "Your notes: (none" in user


def _heavy_repricer(env: HotelEnv, days: int) -> list[int]:
    """The worst agent for context size: each day 13 calls repricing every remaining night with
    distinct prices and one rejected batch with an error per night. Returns each morning's
    context size in characters (full notes and plan)."""
    lo, hi = env.sim.view_hotel_facts()["bar_bounds"]
    h = env.sim.horizon
    sizes = []
    for _ in range(days):
        t = env.sim.state.day
        for k in range(13):
            changes = [
                {"from_night": n, "to_night": n, "bar": lo + (hi - lo) * ((n + k) % 7) / 7}
                for n in range(t, h)
            ]
            env.step({"tool": "set_prices", "args": {"changes": changes}})
        bad = [{"from_night": n, "to_night": n, "bar": -1} for n in range(t, h)]
        env.step({"tool": "set_prices", "args": {"changes": bad}})
        env.step({"tool": "end_day", "args": {}})
        msgs = build_day_messages(env, ["x" * 500] * 5, "p" * 1000)
        sizes.append(sum(len(m["content"]) for m in msgs))
    return sizes


@pytest.fixture(scope="module")
def heavy() -> HotelEnv:
    e = HotelEnv("udaipur_resort_peak")
    e.reset(0)
    e.morning_sizes = _heavy_repricer(e, 14)  # type: ignore[attr-defined]
    return e


def test_day_context_is_bounded_under_heavy_repricing(heavy: HotelEnv) -> None:
    sizes = heavy.morning_sizes  # type: ignore[attr-defined]
    assert max(sizes) <= MAX_DAY_CONTEXT_CHARS, sizes


def test_change_log_names_the_decisions_it_leaves_out(heavy: HotelEnv) -> None:
    text = change_log_block(heavy)
    assert "read_logbook shows them" in text
    assert f"Day {heavy.sim.state.day - 1}: set_prices" in text  # the newest are kept


def test_logbook_output_is_bounded_and_reaches_every_day(heavy: HotelEnv) -> None:
    seen: set[int] = set()
    start = 0
    while start < heavy.sim.state.day:
        text, invalid = read_logbook(heavy, {"from_day": start})
        assert not invalid and len(text) <= LOGBOOK_MAX_CHARS
        days = [int(x.split(" ")[1]) for x in text.splitlines() if x.startswith("Day ")]
        assert days and days[0] == start
        seen.update(days)
        start = days[-1] + 1
        if start < heavy.sim.state.day:
            assert f"ask again from day {start}" in text
    assert set(range(heavy.sim.state.day)) <= seen


def _spam_notes(mem: Memory, days: int, per_day: int) -> list[str]:
    """Write `per_day` full-length notes a day; returns the notes stored."""
    for d in range(days):
        for i in range(per_day):
            mem.write(d, {"text": f"d{d} n{i} " + "x" * 600})
    return list(mem.all_notes)


def test_read_notes_is_bounded_and_pages_through_every_note() -> None:
    from hotel_rl_env.chat.memory import MAX_NOTES_PER_DAY, NOTES_REPLY_MAX_CHARS

    mem = Memory()
    stored = _spam_notes(mem, 40, MAX_NOTES_PER_DAY)
    seen: list[str] = []
    start = 0
    while True:
        text, invalid = mem.read({"from_day": start})
        assert not invalid and len(text) <= NOTES_REPLY_MAX_CHARS
        seen += [x[2:] for x in text.splitlines() if x.startswith("- Day ")]
        if "ask again from day" not in text:
            break
        nxt = int(text.split("ask again from day ")[1].split(" ")[0].rstrip(")"))
        assert nxt > start
        start = nxt
    assert seen == stored


def test_notes_per_day_are_limited() -> None:
    from hotel_rl_env.chat.memory import MAX_NOTES_PER_DAY

    mem = Memory()
    _spam_notes(mem, 1, MAX_NOTES_PER_DAY)
    text, invalid = mem.write(0, {"text": "one more"})
    assert invalid and f"{MAX_NOTES_PER_DAY} notes a day" in text
    assert len(mem.all_notes) == MAX_NOTES_PER_DAY and "one more" not in mem.notes[-1]
    assert mem.write(0, {"text": "a new plan", "slot": "plan"}) == ("Plan saved.", False)
    assert mem.write(1, {"text": "next day"}) == ("Noted.", False)


def test_logbook_reply_is_bounded_at_a_high_call_cap() -> None:
    env = HotelEnv("udaipur_resort_peak", max_tool_calls_per_day=60)
    env.reset(0)
    lo, hi = env.sim.view_hotel_facts()["bar_bounds"]
    for _ in range(2):
        t = env.sim.state.day
        for k in range(59):
            changes = [
                {"from_night": n, "to_night": n, "bar": lo + (hi - lo) * ((n + k) % 7) / 7}
                for n in range(t, env.sim.horizon)
            ]
            env.step({"tool": "set_prices", "args": {"changes": changes}})
        env.step({"tool": "end_day"})
    text, invalid = read_logbook(env, {"from_day": 0})
    assert not invalid and len(text) <= LOGBOOK_MAX_CHARS
    assert "not shown" in text  # what a day too busy for one reply leaves out is named


@pytest.mark.parametrize("change_day,view_day", [(0, 1), (2, 5)])
def test_change_log_says_when_days_are_before_the_season(change_day: int, view_day: int) -> None:
    """The conversion before a price change compares as many request days as there are since it;
    when those reach before day 0 (bookings made before the season) the line says so."""
    env = HotelEnv(SCEN)
    env.reset(0)
    for _ in range(change_day):
        env.step({"tool": "end_day"})
    bar = round(env.sim.state.bar[8] * 1.05)
    change = {"changes": [{"from_night": 8, "to_night": 9, "bar": bar}]}
    assert not env.step({"tool": "set_prices", "args": change})[4]["invalid_action"]
    for _ in range(view_day - change_day):
        env.step({"tool": "end_day"})
    line = next(x for x in change_log_block(env).splitlines() if "conversion" in x)
    assert line.endswith("(negative days are before the season)")


def test_change_log_names_no_pre_season_days_when_there_are_none(env: HotelEnv) -> None:
    _end(env, 3)
    env.step(_prices((8, 9, 5000)))
    _end(env, 2)  # since the change: days 3-4; the same span before: days 1-2
    line = next(x for x in change_log_block(env).splitlines() if "conversion" in x)
    assert "before the season" not in line
