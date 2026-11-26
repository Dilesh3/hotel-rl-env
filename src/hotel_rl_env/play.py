"""Turn-by-turn harness so an agent without an API (e.g. a Claude Code subagent) can play.

The simulation is deterministic, so every call rebuilds the exact state by replaying the action
log on a fresh `HotelChatEnv` (the day protocol the LLM runner and trainers use), then applies the
new action. `day` prints exactly the context the runner gives a model each morning
(`context.build_day_messages`): the system prompt with the hotel facts, the agent's plan and dated
notes, the current settings, the change log, the KPI history and the flash report. Spawning one
fresh agent per day on that context reproduces the runner's daily fresh-context protocol.

Usage:

  hotel-rl-env play new   DIR SCENARIO SEED [--label L]  # start a season
  hotel-rl-env play day   DIR                            # today's full context
  hotel-rl-env play tools DIR                            # JSON schemas of the tools
  hotel-rl-env play step  DIR '<json>'                   # {"tool": "...", "args": {...}}
  hotel-rl-env play score DIR                            # score vs baselines (season over)

`step` also takes the memory tools. `write_note` ({"tool": "write_note", "args": {"text": "...",
"slot": "note" | "plan"}}) stamps a note with the day, keeps the last 5, overwrites the plan only
for slot "plan", and doesn't count toward the limits. Memory is shown from the next morning on. It
lives only in the action log (as stored: {text, slot}), so the replay rebuilds it. The readers
`read_notes` and `read_logbook` print their reply; they are logged too, since each uses one of the
day's memory reads, exactly as in the runner. An invalid memory call is logged (the trajectory
records it as an invalid step) and exits 1.

Every scenario is stored with its config hash (a YAML one by its absolute path): every later
command refuses the season if the scenario no longer loads as the config it started on, and a
directory from an older play that recorded no hash, since it cannot be checked.

Every `step` action may also carry an optional `"why"`: one sentence on why you are doing it, e.g.
{"tool": "set_prices", "args": {...}, "why": "weekend demand is high"}. It is optional, never
reaches the simulation, and is only recorded for the trajectory viewer.

The trajectory's meta records `"play.py"` as the backend (the harness's original name), which the
viewer uses to recognise play runs.
"""

from __future__ import annotations

import json
from pathlib import Path

from hotel_rl_env import scoring
from hotel_rl_env.chat.chat_env import HotelChatEnv
from hotel_rl_env.chat.memory import MEMORY_TOOLS
from hotel_rl_env.config import (
    SCENARIO_ERRORS,
    SIM_VERSION,
    TEXT_VERSION,
    config_hash,
    load_scenario,
    portable_source,
)
from hotel_rl_env.env import unpack_action
from hotel_rl_env.episode import EpisodeResult
from hotel_rl_env.tools import json_args
from hotel_rl_env.trajectory import TrajectoryWriter, episode_end_record, text_version


class PlayError(Exception):
    """The season directory cannot be played on this simulation."""


def _load(d: Path) -> tuple[dict, list[dict]]:
    """The season's meta and action log. The log is replayed on the current simulation, so a
    season is refused unless it started under this sim version on the config its scenario still
    loads as (otherwise its past would be silently rewritten). A directory from before seasons
    recorded their config hash cannot be checked, so it is refused too."""
    meta = json.loads((d / "meta.json").read_text())
    v = meta.get("sim_version")
    if v is not None and int(v) != SIM_VERSION:
        raise PlayError(
            f"{d} was started under sim version {v}; this simulation is version {SIM_VERSION}, "
            "so its actions would not replay to the same season"
        )
    recorded = meta.get("config_hash")
    if recorded is None:
        raise PlayError(
            f"{d} was started by an older play that did not record its scenario's config, so "
            "there is no telling whether its actions would replay to the same season; start "
            "again in another directory (play new DIR SCENARIO SEED), keeping this one as a record"
        )
    try:
        now = config_hash(load_scenario(meta["scenario"]))
    except SCENARIO_ERRORS as e:
        raise PlayError(f"{d}: its scenario no longer loads ({e})") from None
    if now != recorded:
        raise PlayError(
            f"{d}: scenario {meta['scenario']!r} no longer loads as the config the season "
            "started on (an edited YAML?), so its actions would not replay to the same season"
        )
    log = d / "actions.jsonl"
    actions = (
        [json.loads(x) for x in log.read_text().splitlines() if x.strip()] if log.exists() else []
    )
    return meta, actions


def _replay(meta: dict, actions: list[dict]) -> HotelChatEnv:
    """A fresh chat env with the logged actions applied (notes on the day they were written).
    Its `messages` are the current day's morning context: calls never add to them."""
    chat = HotelChatEnv(meta["scenario"])
    chat.reset(meta["seed"])
    for a in actions:
        chat.call(*unpack_action(a))
    return chat


def _why(a: object) -> str:
    """The action's optional `why` (recorded for the viewer, never sent to the simulation)."""
    return str(a.get("why") or "") if isinstance(a, dict) else ""


def cmd_new(d: Path, scenario: str, seed: int, label: str, force: bool = False) -> None:
    """Start a season in `d`. The scenario must load, and a directory whose action log already
    has actions is kept unless `force`. The scenario is stored with its config hash (a YAML path
    absolute)."""
    try:
        cfg = load_scenario(scenario)
    except SCENARIO_ERRORS as e:
        raise PlayError(str(e)) from None
    scenario = portable_source(scenario)
    log = d / "actions.jsonl"
    if not force and log.exists() and log.read_text().strip():
        raise PlayError(
            f"{d} already holds a season with actions; use another directory, or --force to "
            "start over (its actions are erased)"
        )
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "scenario": scenario,
        "seed": seed,
        "label": label,
        "config_hash": config_hash(cfg),
        "sim_version": SIM_VERSION,
        "text_version": TEXT_VERSION,  # what the agent reads; `score` records it
    }
    (d / "meta.json").write_text(json.dumps(meta))
    (d / "actions.jsonl").write_text("")
    print(f"New season: {scenario} seed {seed} in {d}. Run: hotel-rl-env play day {d}")


def cmd_day(d: Path) -> None:
    """The runner's day context, exactly: the morning's messages (a mid-day call shows what the
    day started with, then the calls left)."""
    chat = _replay(*_load(d))
    if chat.done:
        print(f"The season is over. Run: hotel-rl-env play score {d}")
        return
    msgs = chat.messages
    print("=== SYSTEM ===\n" + msgs[0]["content"] + "\n\n=== USER ===\n" + msgs[1]["content"])
    if chat.env.tool_calls_today or chat.env.lookups_today:
        print(chat.env.calls_left_text())


def cmd_tools(d: Path) -> None:
    print(json.dumps(HotelChatEnv(_load(d)[0]["scenario"]).tools, indent=1))


def cmd_step(d: Path, raw: str) -> int:
    """Exit status 1 when nothing was logged (bad JSON, the season is over) or a memory call was
    invalid; otherwise 0 (an invalid env call is logged and counts against the day's limits,
    and its text says why)."""
    meta, actions = _load(d)
    try:
        action = json_args.strict_loads(raw)  # a non-finite number would make the log unscorable
    except ValueError as e:
        print(
            f"Bad JSON ({e}); nothing happened. If shell quoting is the problem, pass - as the "
            "action and give the JSON on stdin, e.g. with a quoted heredoc: "
            f"hotel-rl-env play step {d} - <<'EOF' ... EOF"
        )
        return 1
    name, args = unpack_action(action)
    chat = _replay(meta, actions)
    if chat.done:
        print(f"The season is over. Run: hotel-rl-env play score {d}")
        return 1
    res = chat.call(name, args)
    if name == "write_note":  # logged as stored ({text, slot}), so the replay matches
        action = {"tool": "write_note", "args": res.records[0]["args"]}
    with (d / "actions.jsonl").open("a") as f:
        f.write(json.dumps(action) + "\n")
    print(res.text)  # exactly what the runner's model sees (calls left are in the env's text)
    if chat.done:
        print(f"SEASON OVER. Run: hotel-rl-env play score {d}")
    return 1 if name in MEMORY_TOOLS and res.invalid else 0


def cmd_score(d: Path) -> int:
    meta, actions = _load(d)
    label = meta.get("label") or "subagent"
    chat = HotelChatEnv(meta["scenario"])
    chat.reset(meta["seed"])
    env = chat.env
    with TrajectoryWriter(d / "trajectory.jsonl") as w:
        w.write(
            chat.meta_record(
                label,
                "play.py",
                scenario_source=meta["scenario"],
                source="play",
                # the text the season was played under (scoring may come after a text change)
                text_version=text_version(meta),
            )
        )
        for a in actions:
            name, args = unpack_action(a)
            records = chat.call(name, args).records  # recorded as the env read them
            if name != "write_note":
                records[0] = {**records[0], "content": _why(a)}
            for rec in records:
                w.write(rec)
        if not chat.done:
            print("Season not finished yet.")
            return 1
        result = EpisodeResult.from_env(env, label, env.cfg.name, meta["seed"], **chat.counters)
        scored, error = None, None
        try:
            scored = scoring.score_episode(result, meta["scenario"], meta["seed"])
        except Exception as e:  # never lose the episode_end record (as the runner does)
            error = f"{type(e).__name__}: {e}"
        w.write(episode_end_record(result, scored, score_error=error))
    unscored = {"normalised": None, "normalised_clipped": None, "score_error": error}
    out = {
        "raw": result.raw,
        "profit": result.profit,
        "terminal_value": result.terminal_value,
        **(scored if scored is not None else unscored),
        "diagnostics": result.diagnostics,
    }
    print(json.dumps(out, indent=1, default=str))
    return 0 if error is None else 1
