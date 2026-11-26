"""Replay a trajectory on the simulation, verify every step, and build the display bundle.

The simulation is deterministic, so the recorded actions reproduce every state exactly. The
replay runs on a `HotelChatEnv` under the day rules the meta records (call cap, lookup allowance,
notes shown), so env calls and memory tools replay as they ran. Each replayed step is checked
against the record (text, reward, validity), and each day_end against the replay's (profit,
rating, notes, plan); the first difference raises `ReplayMismatch`.
"""

from __future__ import annotations

from hotel_rl_env.chat.chat_env import CallResult, HotelChatEnv
from hotel_rl_env.chat.memory import MAX_NOTES, MEMORY_TOOLS
from hotel_rl_env.config import (
    DEPARTMENTS,
    ROOM_TYPES,
    SCENARIO_ERRORS,
    TEXT_VERSION,
    ScenarioConfig,
    config_hash,
    load_scenario,
)
from hotel_rl_env.currency import rupees
from hotel_rl_env.env import CAP_PREFIX, DEFAULT_TOOL_CAP, HotelEnv
from hotel_rl_env.sim import guests
from hotel_rl_env.sim.views import WEEKDAYS
from hotel_rl_env.tools import TOOLS
from hotel_rl_env.trajectory import OBS_TEXT_MAX, day_end_record, text_version

BUNDLE_VERSION = 2  # staffing, comp rate, out-of-order and PM-overdue panels
_PLAY_BACKENDS = {"play.py", "claude-code-subagent"}
LOG_ONLY_WARNING = (
    "Log-only view: this trajectory could not be replayed by the current simulation, so room "
    "and guest data are not shown and tool results may be cut at 2000 characters."
)
_NOT_RECORDED = "Not recorded: the day-0 briefing is only available in replay mode"
_NOT_RECORDED_LATER = "Not recorded: the previous day has no recorded steps"
_LOG_BRIEFING = "Morning briefing as recorded"
_LOG_BRIEFING_MODEL = (
    "Morning briefing as recorded (the system message, notes and KPI lines the model was also "
    "given are not in the log)"
)
_CAPPED_LABEL = (
    "recorded: cap notice + next briefing; the agent was sent the tool's result + the cap "
    "notice, which the log does not hold"
)
_AGENT_SOURCES = ("llm", "play")  # both run on the chat env: a capped call shows its own result


class ReplayError(Exception):
    """The trajectory cannot be replayed (no meta, unknown scenario)."""


class ReplayMismatch(ReplayError):
    """A replayed step or record disagrees with the trajectory."""

    def __init__(self, day: int, index: int, tool: str | None, detail: str) -> None:
        self.day = day
        self.index = index
        self.tool = tool
        super().__init__(f"replay mismatch at day {day}, step {index} (tool {tool!r}): {detail}")


def source_kind(meta: dict) -> str:
    """`baseline`, `play` or `llm`: the recorded `source`, else inferred from the backend."""
    if meta.get("source"):
        return meta["source"]
    backend = meta.get("backend")
    if backend == "baseline":
        return "baseline"
    if backend in _PLAY_BACKENDS:
        return "play"
    return "llm"


# --------------------------------------------------------------------------- classification


_RUNNER_OBS = {"no_tool_call", "backend_error"}


def step_kind(rec: dict) -> str:
    """Runner events are told apart by `obs_kind`, not by a missing tool: a
    step with no tool and an `error` observation was an invalid call the env counted, so it is
    replayed."""
    tool = rec.get("tool")
    if rec.get("obs_kind") in _RUNNER_OBS:
        return "runner"
    if rec.get("obs_kind") == "skipped":
        return "skipped"
    if tool in MEMORY_TOOLS:
        return "note"
    spec = TOOLS.get(tool) if isinstance(tool, str) else None
    return "unknown" if spec is None else spec.kind


def is_replayed(rec: dict) -> bool:
    """An env call or a memory tool: everything but runner events and skipped calls."""
    return step_kind(rec) not in ("runner", "skipped")


# --------------------------------------------------------------------------- verification


def _first_difference(recorded: str, replayed: str) -> str:
    n = next(
        (i for i, (a, b) in enumerate(zip(recorded, replayed, strict=False)) if a != b),
        min(len(recorded), len(replayed)),
    )
    lo = max(0, n - 30)
    return (
        f"first difference at char {n}: recorded {recorded[lo : n + 30]!r} "
        f"vs replayed {replayed[lo : n + 30]!r}"
    )


def _verify_step(rec: dict, index: int, replayed: dict, *, check_text: bool) -> None:
    """`replayed` is the replay's step record. Under an older text version only the behaviour
    (reward, validity) of env calls is checked: a memory tool's outcome is the agent's text."""

    def fail(detail: str) -> ReplayMismatch:
        return ReplayMismatch(rec["day"], index, rec.get("tool"), detail)

    if check_text and replayed["obs_text"] != rec["obs_text"]:
        raise fail(_first_difference(rec["obs_text"], replayed["obs_text"]))
    if not check_text and step_kind(rec) == "note":
        return
    for key in ("reward", "invalid"):
        if replayed[key] != rec[key]:
            raise fail(f"{key}: recorded {rec[key]!r} vs replayed {replayed[key]!r}")


def _verify_day_end(closed: dict[int, dict], rec: dict, index: int, *, check_text: bool) -> None:
    """Check a day_end record against the replay's own for that day: profit and rating, and the
    notes and plan when the record holds them (an LLM or play run) and the text is current."""
    day = rec["day"]
    got = closed.get(day)
    if got is None:
        raise ReplayMismatch(
            day, index, "end_day", "day_end recorded but the replay did not close it"
        )
    keys = ["profit", "rating"] + [k for k in ("notes", "plan") if k in rec and check_text]
    for key in keys:
        if got[key] != rec[key]:
            raise ReplayMismatch(
                day,
                index,
                "end_day",
                f"day_end {key}: recorded {rec[key]!r} vs replayed {got[key]!r}",
            )


def _verify_episode_end(env: HotelEnv, rec: dict, index: int) -> None:
    if rec.get("aborted"):
        return
    if not env.sim.done:
        raise ReplayMismatch(
            env.sim.state.day, index, None, "episode_end recorded but replay not finished"
        )
    raw = env.score()["raw"]
    if raw != rec["raw"]:
        raise ReplayMismatch(
            env.sim.state.day,
            index,
            None,
            f"episode_end raw: recorded {rec['raw']!r} vs replayed {raw!r}",
        )


# --------------------------------------------------------------------------- display text


def _closed_summary(day: int, env: HotelEnv) -> str:
    end = day_end_record(env, day)
    return (
        f"Day {day} closed: profit {rupees(end['profit'])}, rating {end['rating']:.2f}. "
        f"The next morning's briefing is shown as day {day + 1}."
    )


def display_text(rec: dict, res: CallResult, source: str, env: HotelEnv) -> tuple[str, str]:
    """(text, text_source) for a replayed step."""
    day = rec["day"]
    if res.info.get("auto_end_day"):
        if source in _AGENT_SOURCES:  # what the chat env sent the agent
            return res.text, "agent"
        if env.sim.done and res.obs is not None:
            return CAP_PREFIX.strip() + "\n\n" + res.obs.text.removeprefix(CAP_PREFIX), "agent"
        return CAP_PREFIX.strip() + "\n\n" + _closed_summary(day, env), "viewer"
    if rec["tool"] == "end_day" and not env.sim.done:
        return _closed_summary(day, env), "viewer"
    return res.text, "agent"


# --------------------------------------------------------------------------- replay


def _make_step(rec: dict, index: int, text: str, text_source: str, *, auto_end: bool) -> dict:
    return {
        "i": index,
        "kind": step_kind(rec),
        "tool": rec.get("tool"),
        "args": rec.get("args"),
        "obs_kind": rec.get("obs_kind"),
        "text": text,
        "text_source": text_source,
        "truncated": False,
        "invalid": rec.get("invalid", False),
        "reasoning": rec.get("reasoning", ""),
        "content": rec.get("content", ""),
        "latency_s": rec.get("latency_s", 0.0),
        "text_parsed": rec.get("text_parsed", False),
        "auto_end": auto_end,
        "text_label": None,  # replaces the page's "viewer summary" label when set
    }


def _replay_step(
    chat: HotelChatEnv, rec: dict, index: int, source: str, *, check_text: bool = True
) -> tuple[dict, CallResult]:
    """Replay and verify one step. With `check_text` False (a trajectory of an older text
    version) the text is not compared and the page shows the recorded text, what the agent saw."""
    try:
        res = chat.call(rec.get("tool"), rec.get("args"))
    except RuntimeError as e:  # the env refuses steps once the season is over
        raise ReplayMismatch(rec["day"], index, rec.get("tool"), f"season is over: {e}") from e
    _verify_step(rec, index, res.records[0], check_text=check_text)
    if check_text:
        text, text_source = display_text(rec, res, source, chat.env)
    else:
        text, text_source = rec.get("obs_text", ""), "agent"
    auto_end = bool(res.info.get("auto_end_day"))
    return _make_step(rec, index, text, text_source, auto_end=auto_end), res


def _recorded_step(rec: dict, index: int) -> dict:
    return _make_step(rec, index, rec.get("obs_text", ""), "agent", auto_end=False)


def _log_only_step(rec: dict, index: int, source: str) -> dict:
    """A step from the record alone. A capped step's record holds the cap notice plus the next
    briefing: a baseline run saw exactly that, while an llm or play agent was
    sent the call's own result and the cap notice."""
    text = rec.get("obs_text", "")
    step = _recorded_step(rec, index)
    step["truncated"] = len(text) == OBS_TEXT_MAX
    step["auto_end"] = step["kind"] not in ("runner", "skipped", "note") and text.startswith(
        CAP_PREFIX
    )
    if step["auto_end"] and source in _AGENT_SOURCES:
        step["text_source"] = "viewer"
        step["text_label"] = _CAPPED_LABEL
    return step


def _make_chat(meta: dict, cfg: ScenarioConfig | None) -> HotelChatEnv:
    """A chat env under the day rules the meta records (defaults for a meta from before they were
    recorded), on `cfg` or the recorded scenario; refused when its config hash is not the one
    the trajectory ran on."""
    if cfg is None:
        name = meta.get("scenario_source") or meta.get("scenario")
        if not isinstance(name, str):
            raise ReplayError("trajectory meta names no scenario")
        try:
            cfg = load_scenario(name)
        except SCENARIO_ERRORS as e:
            raise ReplayError(f"cannot load scenario {name!r}: {e}") from e
    recorded = meta.get("config_hash")
    if recorded is not None and recorded != config_hash(cfg):
        raise ReplayError(
            f"the trajectory ran on config {recorded}, but scenario {cfg.name!r} now loads as "
            f"{config_hash(cfg)} (an edited YAML or another scenario)"
        )
    return HotelChatEnv(
        cfg,
        max_tool_calls_per_day=meta.get("max_tool_calls_per_day") or DEFAULT_TOOL_CAP,
        max_lookups_per_day=meta.get("max_lookups_per_day"),
        max_notes=MAX_NOTES if meta.get("max_notes") is None else meta["max_notes"],
    )


# --------------------------------------------------------------------------- morning and night


def _context(source: str, chat: HotelChatEnv, version: int) -> dict:
    """What the agent was given this morning: the chat env's morning messages, which it
    builds from the env and the agent's memory exactly as the runner and `play` do. Under an
    older text version (`version`) they are rebuilt with the current text, and labelled so."""
    if source == "baseline":
        label = "Morning briefing (the baseline reads the same data as structured fields)"
        user = chat.env.briefing().text
        return {"label": label, "system": None, "user": user, "truncated": False}
    system, user = chat.messages[0], chat.messages[1]
    label = "Morning message sent to the model"
    if version != TEXT_VERSION:
        label = (
            f"Morning message rebuilt with the current text (the run used text version "
            f"{version}, so its wording may have differed)"
        )
    return {
        "label": label,
        "system": system["content"],
        "user": user["content"],
        "truncated": False,
    }


def _hotel_info(env: HotelEnv) -> dict:
    cfg = env.cfg
    order = {name: i for i, name in enumerate(ROOM_TYPES)}
    rooms = sorted(env.sim.state.rooms, key=lambda r: (order[r.room_type], r.id))
    lo, hi = env.sim.view_hotel_facts()["bar_bounds"]
    base = round(cfg.positioning * cfg.comp_base, 2)
    extra = {"standard": 0.0, "premium": cfg.premium_differential}
    return {
        "horizon": cfg.horizon_days,
        "premium_differential": cfg.premium_differential,
        "room_types": [
            {
                "name": name,
                "count": cfg.rooms[name],
                "base_price": base + extra[name],
                "min_price": lo + extra[name],
                "max_price": hi + extra[name],
            }
            for name in ROOM_TYPES
        ],
        "rooms": [{"id": r.id, "type": r.room_type} for r in rooms],
    }


def _lit_ids(rooms: list, occupied: dict[str, int]) -> set[str]:
    """Per type, light in-service rooms then out-of-order ones (id order) up to N."""
    lit: set[str] = set()
    for name, n in occupied.items():
        mine = sorted((r for r in rooms if r.room_type == name), key=lambda r: r.id)
        mine.sort(key=lambda r: r.status != "in_service")  # stable: in-service first
        lit.update(r.id for r in mine[:n])
    return lit


def _survey(rows: list[dict]) -> dict | None:
    """The night's survey responses: count and mean sub-scores (None when nobody answered)."""
    means = guests.survey_means(rows)
    return None if means is None else {"n": len(rows), **means}


def _night(env: HotelEnv, day: int, hotel: dict) -> dict:
    """The closed night's display data: occupancy by type, ADR, RevPAR, comp rate,
    walks, staffing by department, out-of-order and PM-overdue counts, the survey and ledger."""
    st, cfg = env.sim.state, env.cfg
    ns = next(n for n in st.night_stats if n.day == day)
    led = next(x for x in st.ledger if x.day == day)
    occ_total = sum(ns.occupied.values())
    by_id = {r.id: r for r in st.rooms}
    lit = _lit_ids(st.rooms, ns.occupied)
    return {
        "occupied": {t: ns.occupied.get(t, 0) for t in ROOM_TYPES},
        "occupied_total": occ_total,
        "occupancy_pct": round(100.0 * occ_total / cfg.total_rooms, 1),
        "arrivals": ns.arrivals,
        "departures": ns.departures,
        "stayovers": ns.stayovers,
        "walked": ns.walked,
        "upgraded": ns.upgraded,
        "no_shows": ns.no_shows,
        "bookings": ns.bookings,
        "cancellations": ns.cancellations,
        "room_revenue": round(ns.room_revenue, 2),
        "revenue": round(led.revenue, 2),
        "costs": round(led.costs, 2),
        "profit": round(led.profit, 2),
        "ledger": {k: round(v, 2) for k, v in led.lines.items() if round(v, 2) != 0},
        "adr": round(ns.room_revenue / occ_total, 2) if occ_total else 0.0,
        "revpar": round(ns.room_revenue / cfg.total_rooms, 2),
        "comp_rate": round(ns.comp_rate, 2),
        "comp_occupancy_pct": round(100.0 * ns.comp_occupancy, 1),
        "bar": st.bar[day],
        "staffing": {
            d: {
                "work": round(ns.work.get(d, 0.0), 1),
                "capacity": round(ns.capacity.get(d, 0.0), 1),
                "premium_hours": round(ns.premium_hours.get(d, 0.0), 1),
                "approved": st.departments[d].approved,
                "filled": st.departments[d].filled,
            }
            for d in DEPARTMENTS
        },
        "out_of_order": ns.out_of_order,
        "pm_overdue": ns.pm_overdue,
        "breakdowns": ns.breakdowns,
        "survey": _survey([r for r in st.survey if r["day"] == day]),
        "rooms": [
            {
                "id": r["id"],
                "status": by_id[r["id"]].status,
                "condition": round(by_id[r["id"]].condition, 2),
                "lit": r["id"] in lit,
            }
            for r in hotel["rooms"]
        ],
    }


def score_section(records: list[dict], baselines: dict | None) -> dict | None:
    """The bundle's `score`: the episode_end record, completed by `baselines` where it has none."""
    return _score(next((r for r in records if r.get("type") == "episode_end"), None), baselines)


def _score(episode_end: dict | None, baselines: dict | None) -> dict | None:
    if episode_end is None or episode_end.get("aborted"):
        return None
    given = baselines or {}
    rec_base = episode_end.get("baselines")

    def pick(key: str) -> object:
        return episode_end[key] if episode_end.get(key) is not None else given.get(key)

    return {
        "raw": episode_end["raw"],
        "profit": episode_end["profit"],
        "terminal_value": episode_end["terminal_value"],
        "normalised": pick("normalised"),
        "normalised_clipped": pick("normalised_clipped"),
        "baselines": rec_base if rec_base is not None else given.get("baselines"),
        "score_error": episode_end.get("score_error"),
        "diagnostics": episode_end.get("diagnostics"),
    }


# --------------------------------------------------------------------------- build


def _run_info(meta: dict, episode_end: dict | None, *, mode: str, tool_cap: object) -> dict:
    end = episode_end or {}
    return {
        "scenario": meta.get("scenario"),
        "seed": meta.get("seed"),
        "model": meta.get("model"),
        "backend": meta.get("backend"),
        "source": source_kind(meta),
        "version": meta.get("version"),
        "tool_cap": tool_cap,
        "mode": mode,
        "complete": episode_end is not None,
        "aborted": bool(end.get("aborted", False)),
        "abort_reason": end.get("abort_reason"),
        "warning": LOG_ONLY_WARNING if mode == "log_only" else None,
    }


def _tools_map() -> dict[str, str]:
    return {
        **{name: spec.kind for name, spec in TOOLS.items()},
        **dict.fromkeys(MEMORY_TOOLS, "note"),
    }


def _day_entry(days: dict[int, dict], day: int) -> dict:
    return days.setdefault(
        day,
        {
            "day": day,
            "weekday": None,
            "context": None,
            "steps": [],
            "night": None,
            "day_end": None,
        },
    )


def _day_end(rec: dict) -> dict:
    return {"profit": rec["profit"], "rating": rec["rating"]}


def _replay_days(
    records: list[dict], chat: HotelChatEnv, source: str, hotel: dict, *, version: int
) -> tuple[list[dict], list[str]]:
    """Replay every record on the freshly reset `chat` (text compared only when `version` is the
    current text version); returns the days and the notes held at the end."""
    check_text = version == TEXT_VERSION
    env = chat.env
    days: dict[int, dict] = {}
    closed: dict[int, dict] = {}  # the replay's day_end record of each closed day
    index = 0
    try:
        for rec in records:
            kind = rec.get("type")
            if kind == "step":
                day = rec["day"]
                entry = _day_entry(days, day)
                if entry["context"] is None:  # the day's first step: snapshot the morning
                    entry["weekday"] = WEEKDAYS[env.cfg.weekday(day)]
                    entry["context"] = _context(source, chat, version)
                if is_replayed(rec):
                    step, res = _replay_step(chat, rec, index, source, check_text=check_text)
                    if res.day_ended:
                        closed[day] = res.records[-1]
                        entry["night"] = _night(env, day, hotel)
                else:
                    step = _recorded_step(rec, index)
                entry["steps"].append(step)
                index += 1
            elif kind == "day_end":
                _verify_day_end(closed, rec, index, check_text=check_text)
                _day_entry(days, rec["day"])["day_end"] = _day_end(rec)
            elif kind == "episode_end":
                _verify_episode_end(env, rec, index)
    except KeyError as e:  # a record lacks a field every writer sets
        raise ReplayError(f"malformed record at step {index}: missing field {e}") from e
    except StopIteration as e:  # the simulation kept no night or ledger row for the day
        raise ReplayError(f"no night record for the day closed at step {index}") from e
    return [days[d] for d in sorted(days)], chat.memory.notes


def _log_only_days(records: list[dict], source: str) -> list[dict]:
    """Days built from the records alone: nothing is replayed or verified. The context is only the
    recorded briefing (the previous day's closing result), never the full morning message."""
    days: dict[int, dict] = {}
    for index, rec in enumerate(r for r in records if r.get("type") == "step"):
        _day_entry(days, rec["day"])["steps"].append(_log_only_step(rec, index, source))
    for rec in records:
        if rec.get("type") == "day_end":
            _day_entry(days, rec["day"])["day_end"] = _day_end(rec)
    for day, entry in days.items():
        closing = [
            s
            for s in days.get(day - 1, {"steps": []})["steps"]
            if s["kind"] not in ("runner", "skipped", "note")
        ]
        if closing:
            text = closing[-1]["text"]
            entry["context"] = {
                "label": _LOG_BRIEFING if source == "baseline" else _LOG_BRIEFING_MODEL,
                "system": None,
                "user": text,
                "truncated": len(text) == OBS_TEXT_MAX,
            }
        else:
            label = _NOT_RECORDED if day == 0 else _NOT_RECORDED_LATER
            entry["context"] = {"label": label, "system": None, "user": "", "truncated": False}
    return [days[d] for d in sorted(days)]


def build_bundle(
    records: list[dict],
    *,
    log_only: bool = False,
    baselines: dict | None = None,
    cfg: ScenarioConfig | None = None,
) -> dict:
    """Replay `records`, verify them, and return the JSON-safe display bundle.

    `cfg` replaces the scenario lookup. `baselines` is
    `score_episode` output, used when the episode_end record carries none. With `log_only` nothing
    is replayed: the bundle is built from the records alone."""
    meta = next((r for r in records if r.get("type") == "meta"), None)
    if meta is None:
        raise ReplayError("trajectory has no meta record")
    episode_end = next((r for r in records if r.get("type") == "episode_end"), None)
    source = source_kind(meta)
    if log_only:
        run = _run_info(
            meta,
            episode_end,
            mode="log_only",
            tool_cap=meta.get("max_tool_calls_per_day") or DEFAULT_TOOL_CAP,
        )
        hotel, days, notes = None, _log_only_days(records, source), None
    else:
        chat = _make_chat(meta, cfg)
        chat.reset(meta["seed"])
        hotel = _hotel_info(chat.env)
        days, held = _replay_days(records, chat, source, hotel, version=text_version(meta))
        notes = held if source != "baseline" else None
        run = _run_info(
            meta,
            episode_end,
            mode="replay",
            tool_cap=chat.env.max_tool_calls_per_day,
        )
    return {
        "bundle_version": BUNDLE_VERSION,
        "run": run,
        "hotel": hotel,
        "tools": _tools_map(),
        "score": score_section(records, baselines),
        "notes_final": notes,
        "days": days,
    }
