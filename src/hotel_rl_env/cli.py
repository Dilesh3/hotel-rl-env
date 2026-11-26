"""Command-line interface: list-scenarios, baseline, run, score, view, play.

`run` is built for long unattended LLM episodes: one flushed progress line per day, the
trajectory flushed record by record, and Ctrl-C closes the file with everything written so far.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from hotel_rl_env import play, scenario_gen
from hotel_rl_env.config import SCENARIO_ERRORS, SIM_VERSION, list_scenarios, load_scenario
from hotel_rl_env.env import DEFAULT_TOOL_CAP
from hotel_rl_env.episode import EpisodeResult
from hotel_rl_env.llm import anthropic_backend, openai_backend
from hotel_rl_env.llm.backend import ChatBackend
from hotel_rl_env.policies import DoNothingPolicy, HeuristicPolicy, OraclePolicy
from hotel_rl_env.scoring import (
    baseline_results,
    normalise,
    score_record,
)
from hotel_rl_env.trajectory import TrajectoryWriter, read_trajectory, sim_version
from hotel_rl_env.viewer import ReplayError, build_page

BASELINE_POLICIES = {
    "do_nothing": DoNothingPolicy,
    "heuristic": HeuristicPolicy,
    "oracle": OraclePolicy,
}
# An OpenAI-compatible run names its model (`--model`); the backends own the defaults.
DEFAULT_MODELS = {"anthropic": anthropic_backend.DEFAULT_MODEL}
DEFAULT_BASE_URL = openai_backend.DEFAULT_BASE_URL
EXIT_INTERRUPTED = 130
EXIT_ABORTED = 3  # the episode was aborted (dead backend): there is no score
DEFAULT_REQUEST_TIMEOUT = openai_backend.DEFAULT_TIMEOUT


# --------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hotel-rl-env",
        description="Hotel management simulation for evaluating LLM agents.",
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser("list-scenarios", help="list the scenario names")
    p.add_argument("--all", action="store_true", help="include the held-out scenarios")

    def episode_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--scenario", required=True, help="scenario name or YAML path")
        p.add_argument("--seed", type=int, required=True)

    p = sub.add_parser("baseline", help="run the baseline policies and print a score table")
    episode_args(p)
    p.add_argument("--policy", choices=[*BASELINE_POLICIES, "all"], default="all")
    p.add_argument("--out", help="also write the table as JSON to this path")

    p = sub.add_parser("run", help="run one LLM agent episode")
    episode_args(p)
    p.add_argument("--backend", choices=["openai", "anthropic"], required=True)
    p.add_argument(
        "--model",
        default=None,
        help=f"required with openai; anthropic default: {DEFAULT_MODELS['anthropic']}",
    )
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible API URL")
    p.add_argument("--max-tool-calls-per-day", type=int, default=DEFAULT_TOOL_CAP)
    p.add_argument("--out", help="trajectory path (default: runs/<scenario>-s<seed>-...jsonl)")
    p.add_argument("--no-baselines", action="store_true", help="skip scoring against the baselines")
    p.add_argument(
        "--request-timeout",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT,
        metavar="SECONDS",
        help="per-request timeout of the OpenAI-compatible backend (default: %(default)s)",
    )

    p = sub.add_parser("score", help="print the scores of a trajectory")
    p.add_argument("--trajectory", required=True)

    p = sub.add_parser("view", help="write a standalone HTML page that replays a trajectory")
    p.add_argument("--trajectory", required=True)
    p.add_argument("--out", default=None, help="default: the trajectory path with .html")
    p.add_argument(
        "--log-only",
        action="store_true",
        help="show the recorded log without replaying it (for another sim version)",
    )
    p.add_argument("--no-baselines", action="store_true", help="do not compute the baseline scores")

    p = sub.add_parser(
        "play", help="play a season one tool call at a time (for agents without an API)"
    )
    play_sub = p.add_subparsers(dest="play_command", metavar="ACTION", required=True)
    q = play_sub.add_parser("new", help="start a season in DIR")
    q.add_argument("dir")
    q.add_argument("scenario")
    q.add_argument("seed", type=int)
    q.add_argument("--label", default="subagent", help="recorded as the model name")
    q.add_argument("--force", action="store_true", help="start over in a DIR that has actions")
    q = play_sub.add_parser("day", help="print today's full context, as the runner gives it")
    q.add_argument("dir")
    q = play_sub.add_parser("tools", help="print the tool schemas")
    q.add_argument("dir")
    q = play_sub.add_parser("step", help='take one action: \'{"tool": ..., "args": {...}}\'')
    q.add_argument("dir")
    q.add_argument(
        "action",
        help='the action as JSON (an optional "why" is recorded), or - to read it from stdin',
    )
    q = play_sub.add_parser("score", help="write the trajectory and score the finished season")
    q.add_argument("dir")
    return parser


# --------------------------------------------------------------------------- helpers


def model_name(args: argparse.Namespace) -> str:
    return args.model or DEFAULT_MODELS[args.backend]


def make_backend(args: argparse.Namespace) -> ChatBackend:
    """Build the chat backend (tests monkeypatch this to avoid the network)."""
    if args.backend == "anthropic":
        return anthropic_backend.AnthropicBackend(model=model_name(args))
    return openai_backend.OpenAICompatBackend(
        model=model_name(args),
        base_url=args.base_url,
        timeout=getattr(args, "request_timeout", DEFAULT_REQUEST_TIMEOUT),
    )


def default_run_path(scenario: str, seed: int, model: str, stamp: str | None = None) -> Path:
    stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")

    def safe(s: str) -> str:  # a portable file name (a generated name has colons)
        return re.sub(r"[^A-Za-z0-9._-]+", "_", s)

    return Path("runs") / f"{safe(Path(scenario).stem)}-s{seed}-{safe(model)}-{stamp}.jsonl"


def _err(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)


def _row(result: EpisodeResult, none_raw: float, oracle_raw: float) -> dict:
    unclipped, clipped = normalise(result.raw, none_raw, oracle_raw)
    d = result.diagnostics
    return {
        "policy": result.policy,
        "raw": result.raw,
        "profit": result.profit,
        "terminal_value": result.terminal_value,
        "adr": d["adr"],
        "walked": d["walked"],
        "occupancy": d["occupancy_avg"],
        "normalised": unclipped,
        "normalised_clipped": clipped,
    }


# --------------------------------------------------------------------------- commands


def cmd_list(args: argparse.Namespace) -> int:
    for name in list_scenarios(include_heldout=args.all):
        cfg = load_scenario(name)
        tag = "  [held-out]" if cfg.heldout else ""
        print(f"{name:22s} {cfg.horizon_days:3d} days {cfg.total_rooms:4d} rooms{tag}")
    print(
        f"\nGenerated training variants of a public scenario: {scenario_gen.NAME_FORM}, e.g. "
        f"{scenario_gen.name_of(list_scenarios()[0], 17)} (the calendar, hidden shocks and levels "
        "vary with the seed)."
    )
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    b = baseline_results(args.scenario, args.seed)
    names = list(BASELINE_POLICIES) if args.policy == "all" else [args.policy]
    rows = [_row(b[n], b["do_nothing"].raw, b["oracle"].raw) for n in names]
    cfg = load_scenario(args.scenario)
    print(f"{cfg.name} seed {args.seed}")
    print(
        f"{'policy':12s} {'raw':>12s} {'profit':>12s} {'terminal':>10s} "
        f"{'ADR':>7s} {'walked':>6s} {'occupancy':>9s} {'normalised':>10s}"
    )
    for r in rows:
        print(
            f"{r['policy']:12s} {r['raw']:>12,.0f} {r['profit']:>12,.0f} "
            f"{r['terminal_value']:>10,.0f} {r['adr']:>7.2f} {r['walked']:>6d} "
            f"{100 * r['occupancy']:>8.1f}% {r['normalised']:>10.3f}"
        )
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "scenario": cfg.name,
            "seed": args.seed,
            "results": rows,
        }
        out.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from hotel_rl_env.env import HotelEnv
    from hotel_rl_env.llm.runner import LLMAgent

    if args.max_tool_calls_per_day < 1:
        _err("--max-tool-calls-per-day must be >= 1")
        return 2
    if args.model is None and args.backend not in DEFAULT_MODELS:
        _err(f"--model is required with --backend {args.backend}")
        return 2
    env = HotelEnv(args.scenario, max_tool_calls_per_day=args.max_tool_calls_per_day)
    backend = make_backend(args)
    out = Path(args.out) if args.out else default_run_path(args.scenario, args.seed, backend.model)
    print(f"{env.cfg.name} seed {args.seed}: {backend.name}/{backend.model} -> {out}", flush=True)
    agent = LLMAgent(backend)
    try:
        with TrajectoryWriter(out) as writer:
            agent.run_episode(
                env,
                args.seed,
                writer=writer,
                progress=lambda line: print(line, flush=True),
                compute_baselines=not args.no_baselines,
                scenario_source=args.scenario,
            )
    except KeyboardInterrupt:
        print(f"Interrupted; partial trajectory kept in {out}", file=sys.stderr, flush=True)
        return EXIT_INTERRUPTED
    end = read_trajectory(out)[-1]
    if end.get("aborted"):
        print(json.dumps(end, indent=2), flush=True)
        print(
            f"ABORTED: {end.get('abort_reason')}. No score; trajectory in {out}",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_ABORTED
    errors = (end.get("diagnostics") or {}).get("backend_errors", 0)
    if errors:
        print(
            f"warning: {errors} backend error(s) ended day(s) early; those days were played as "
            "do-nothing, so treat this score with care",
            file=sys.stderr,
            flush=True,
        )
    summary = {k: end[k] for k in ("raw", "profit", "terminal_value", "normalised")}
    summary |= {
        "normalised_clipped": end["normalised_clipped"],
        "score_error": end.get("score_error"),
        "baselines": end["baselines"],
        "diagnostics": end["diagnostics"],
        "trajectory": str(out),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    records = read_trajectory(args.trajectory)
    meta = next((r for r in records if r.get("type") == "meta"), None)
    end = next((r for r in reversed(records) if r.get("type") == "episode_end"), None)
    if meta is None or end is None:
        _err(f"{args.trajectory}: no meta or episode_end record (an unfinished episode?)")
        return 1
    out = {
        "scenario": meta["scenario"],
        "seed": meta["seed"],
        "model": meta.get("model"),
        "raw": end["raw"],
        "profit": end.get("profit"),
        "terminal_value": end.get("terminal_value"),
        "normalised": end["normalised"],
        "normalised_clipped": end["normalised_clipped"],
        "baselines": end["baselines"],
        "recomputed": False,
    }
    if end.get("aborted"):  # never score (or re-score) an aborted episode, in any sim version
        out |= {"aborted": True, "abort_reason": end.get("abort_reason")}
        print(json.dumps(out, indent=2))
        _err(f"ABORTED: {end.get('abort_reason')}; this trajectory has no score")
        return EXIT_ABORTED
    v = sim_version(meta)
    if v != SIM_VERSION:  # another simulation: the baselines are not comparable
        print(
            json.dumps(
                out | {"normalised": None, "normalised_clipped": None, "baselines": None}, indent=2
            )
        )
        _err(f"sim version {v}: not comparable with current baselines")
        return 1
    if end.get("score_error"):  # the runner refused these baselines; don't silently use them
        out["score_error"] = end["score_error"]
        print(json.dumps(out, indent=2))
        _err(f"not scored: {end['score_error']}")
        return 1
    if end["normalised"] is None:
        try:
            scored = score_record(meta, end)
        except ValueError as e:  # e.g. the scenario no longer loads as the config it ran on
            out["score_error"] = f"{type(e).__name__}: {e}"
            print(json.dumps(out, indent=2))
            _err(f"not scored: {e}")
            return 1
        out |= {
            "normalised": scored["normalised"],
            "normalised_clipped": scored["normalised_clipped"],
            "baselines": scored["baselines"],
            "recomputed": True,
        }
        if meta.get("config_hash") is None:  # from before configs were hashed
            print(  # a warning, not an error: the score stands
                "note: the trajectory records no config hash, so it was scored against "
                f"{meta.get('scenario_source') or meta['scenario']!r} as it loads now",
                file=sys.stderr,
            )
    print(json.dumps(out, indent=2))
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    records = read_trajectory(args.trajectory)
    try:
        page = build_page(records, log_only=args.log_only, compute_baselines=not args.no_baselines)
    except ReplayError as e:
        _err(f"{e}\nrerun with --log-only to view the recorded log without replay")
        return 1
    out = Path(args.out) if args.out else Path(args.trajectory).with_suffix(".html")
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out}")
    return 0


def cmd_play(args: argparse.Namespace) -> int:
    """Exit status 1 when a `step` logged nothing or was an invalid memory call, or `score`
    found the season unfinished or could not score it."""
    d = Path(args.dir)
    if args.play_command != "new" and not (d / "meta.json").is_file():
        _err(f"{d} holds no season; start one with: hotel-rl-env play new {d} SCENARIO SEED")
        return 1
    try:
        return _play(args, d)
    except play.PlayError as e:
        _err(str(e))
        return 1


def _play(args: argparse.Namespace, d: Path) -> int:
    match args.play_command:
        case "new":
            play.cmd_new(d, args.scenario, args.seed, args.label, args.force)
        case "day":
            play.cmd_day(d)
        case "tools":
            play.cmd_tools(d)
        case "step":
            return play.cmd_step(d, sys.stdin.read() if args.action == "-" else args.action)
        case "score":
            return play.cmd_score(d)
    return 0


COMMANDS = {
    "list-scenarios": cmd_list,
    "baseline": cmd_baseline,
    "run": cmd_run,
    "score": cmd_score,
    "view": cmd_view,
    "play": cmd_play,
}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_usage(sys.stderr)
        return 2
    try:
        return COMMANDS[args.command](args)
    except SCENARIO_ERRORS as e:
        _err(str(e).strip("'\""))
        return 2
