"""The Claude benchmark: one fresh, sandboxed `claude -p` day-agent per day of each season.

`uv run python scripts/bench/run.py --label sonnet --model claude-sonnet-5-5 --workers 4
[--scenarios ...] [--seeds ...] [--pairs scenario:seed ...] [--runs runs/v3]` plays every season
through `hotel-rl-env play` into `<runs>/<label>-<scenario>-s<seed>/`. It needs the Claude Code
CLI (`claude`) logged in. It resumes each season from its action log, so re-running continues
where it stopped; a `STOP` file in the runs directory stops it between days.

Sandbox (benchmark protocol requirement):
- the day-agent runs from an opaque directory outside the repository (`BENCH_SANDBOX`, default
  a temp directory), whose only entry is a `season` symlink to its season; its prompt holds
  neither the seed nor the real path;
- its only tool is Bash, allowed only `hotel-rl-env play day season` and
  `hotel-rl-env play step season ...` (dontAsk mode denies anything else, reads outside the
  sandbox included); safe mode, no MCP servers, no settings but local, no slash commands;
- the `hotel-rl-env` on its PATH is a wrapper (`WRAPPER`) that refuses every call once the
  agent's own day has ended, so each day gets a fresh agent.

A day-agent that stops without ending the day gets a fresh retry on the same day (it sees the
calls left); after `ATTEMPTS` the day is ended automatically (the runner's equivalent). An API
error (usage limit, network) is never counted as an attempt: the orchestrator waits and retries.
Every agent's full session (stream-json, with thinking summaries) is kept in `<season>/agents/`.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hotel_rl_env.play import _load, _replay

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "runs" / "v3"  # set from --runs in main()
CLI = Path(sys.executable).parent / "hotel-rl-env"
SANDBOX = Path(os.environ.get("BENCH_SANDBOX", Path(tempfile.gettempdir()) / "hotel-bench"))
WRAPPER = """#!{python} -I
# Day-agent wrapper: `play day|step season` only, and only while the agent's own day is open
# (BENCH_DAY, set by the orchestrator). Once that day has ended, every call is refused.
import os
import sys
from pathlib import Path

args = sys.argv[1:]
if len(args) < 3 or args[0] != "play" or args[1] not in ("day", "step") or args[2] != "season":
    print("Only `hotel-rl-env play day season` and `hotel-rl-env play step season '<json>'` "
          "are available.")
    sys.exit(2)
from hotel_rl_env.play import _load, _replay

chat = _replay(*_load(Path("season")))
if chat.done or chat.day != int(os.environ["BENCH_DAY"]):
    print("Your day is over: end_day has run and the next day belongs to the next manager. "
          "Stop now and make no more calls.")
    sys.exit(0)
from hotel_rl_env.cli import main

sys.exit(main(args))
"""
PUBLIC = [
    "delhi_city_conference",
    "goa_boutique_offseason",
    "nagpur_aging_property",
    "udaipur_resort_peak",
]
HELDOUT = sorted(p.stem for p in (REPO / "src/hotel_rl_env/scenarios/heldout").glob("*.yaml"))
SEEDS = [1000, 1001, 1002, 1003, 1004]
DAY_TIMEOUT = 900  # seconds per day-agent
# thinking summaries in the transcripts (display only: the API summarises the model's thinking
# instead of omitting it; the first round, before 2026-11-19 09:26, ran without it)
AGENT_SETTINGS = '{"showThinkingSummaries": true}'
ATTEMPTS = 3  # day-agents per day before the automatic end_day

SYSTEM = (
    "You make tool calls for a hotel simulation through the Bash tool, as the user's message "
    "describes. Act with tool calls; keep any text brief."
)

PROMPT = """You are the general manager of a hotel, handling one day of the season. Below are \
the JSON schemas of your tools and today's full context from the hotel's system (=== SYSTEM === \
and === USER ===). A different manager handles each day with a fresh context: only what you save \
with write_note (your plan and notes) carries over to tomorrow.

To make a tool call, run this shell command with the Bash tool, one call per command:

hotel-rl-env play step season '{{"tool": "<tool name>", "args": {{<arguments>}}, "why": "<one sentence: why you do this>"}}'

- The JSON goes inside single quotes, so it must contain no apostrophe (') at all, in notes \
and in "why" alike: write "do not", not "don't", and "last season rates", not "last season's \
rates".
- A command with an apostrophe is denied (a permission error that mentions "don't ask" mode). \
If a call is denied, remove every apostrophe from it and run it again. A denial is never a \
reason to stop.
- The command prints the tool's result, including the calls you have left today.
- `hotel-rl-env play day season` reprints today's context. No other command is available.

Work through the day as the context describes: look things up, make your decisions, write notes \
for tomorrow, then end the day:
hotel-rl-env play step season '{{"tool": "end_day", "args": {{}}, "why": "<one sentence>"}}'
Do not stop before end_day has run. When it has (or a result says the day or the season is \
over), stop.

=== TOOL SCHEMAS ===
{tools}

{context}"""  # noqa: E501 (the prompt is verbatim, as recorded in protocol.json)

_log_lock = threading.Lock()


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    with _log_lock:
        with (ROOT / "bench.log").open("a") as f:
            f.write(line + "\n")
        print(line, flush=True)


def state(d: Path) -> tuple[int, bool]:
    chat = _replay(*_load(d))
    return chat.day, chat.done


def cli(*args: str) -> str:
    return subprocess.run(
        [str(CLI), "play", *args], capture_output=True, text=True, check=False
    ).stdout


def child_env(sbx_bin: Path, day: int) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not (k.startswith("CLAUDE") or k.startswith("ANTHROPIC") or k == "VIRTUAL_ENV")
    }
    env["PATH"] = f"{sbx_bin}:{env.get('PATH', '/usr/bin:/bin')}"
    env["BENCH_DAY"] = str(day)  # the wrapper refuses every call once this day has ended
    return env


def run_agent(model: str, cwd: Path, prompt: str, out: Path, day: int) -> dict:
    cmd = [
        "claude", "-p", "--model", model, "--safe-mode", "--strict-mcp-config",
        "--setting-sources", "local", "--disable-slash-commands", "--no-session-persistence",
        "--tools", "Bash",
        "--allowedTools", "Bash(hotel-rl-env play day season)",
        "Bash(hotel-rl-env play step season:*)",
        "--permission-mode", "dontAsk", "--permission-prompts", "none",
        "--settings", AGENT_SETTINGS, "--thinking-display", "summarized",
        "--system-prompt", SYSTEM, "--output-format", "stream-json", "--verbose", prompt,
    ]  # fmt: skip
    try:
        p = subprocess.run(
            cmd, cwd=cwd, env=child_env(SANDBOX / "bin", day), capture_output=True, text=True,
            timeout=DAY_TIMEOUT, check=False,
        )  # fmt: skip
        stdout, stderr, code = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr, code = "timeout", -1
    # the whole session, one JSON message per line (assistant text, thinking and tool calls,
    # tool results, the final result record); stderr kept for a failed run
    out.write_text(
        (stdout or "")
        + (json.dumps({"stderr": stderr[-4000:], "code": code}) + "\n" if code else "")
    )
    res = {"is_error": True, "result": stderr[-500:]}
    for line in reversed((stdout or "").splitlines()):
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("type") == "result":
            res = msg
            break
    res["exit_code"] = code
    res["timeout"] = code == -1  # the agent hung: its own failure, an attempt
    return res


def season(scenario: str, seed: int, label: str, model: str, max_days: int = 10**6) -> None:
    d = ROOT / f"{label}-{scenario}-s{seed}"
    if not (d / "meta.json").exists():
        cli("new", str(d), scenario, str(seed), "--label", label)
    sid_file = d / "sandbox_id"
    if not sid_file.exists():
        sid_file.write_text(secrets.token_hex(6))
    sbx = SANDBOX / "sbx" / sid_file.read_text().strip()
    sbx.mkdir(parents=True, exist_ok=True)
    link = sbx / "season"
    if not link.is_symlink():
        link.symlink_to(d)
    (d / "agents").mkdir(exist_ok=True)
    tools = cli("tools", str(d))
    proto = d / "protocol.json"
    if not proto.exists():
        ver = subprocess.run(["claude", "--version"], capture_output=True, text=True).stdout
        proto.write_text(json.dumps({
            "label": label, "model": model, "claude_cli": ver.strip(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "system_prompt": SYSTEM,
            "prompt_template": PROMPT, "day_timeout_s": DAY_TIMEOUT, "attempts": ATTEMPTS,
            "sandbox": "opaque cwd outside the repo with a season symlink; Bash only, allowed "
                       "play day|step season; dontAsk; safe mode; no MCP; wrapper refuses calls "
                       "once BENCH_DAY has ended",
            "transcripts": "agents/dayNN-aK.jsonl (stream-json); earlier days may be .json "
                           "(final result only)",
            "agent_settings": AGENT_SETTINGS, "thinking_display": "summarized",
        }, indent=1))  # fmt: skip
    stats_file = d / "bench_stats.json"
    stats = json.loads(stats_file.read_text()) if stats_file.exists() else {
        "forced_end_days": [], "retries": 0, "cost_usd": 0.0, "agent_turns": 0, "denials": 0,
    }  # fmt: skip
    while True:
        day, done = state(d)
        if done or max_days <= 0 or (ROOT / "STOP").exists():
            break
        max_days -= 1
        attempt = 0
        infra_waits = 0
        while attempt < ATTEMPTS:
            context = subprocess.run(
                [str(CLI), "play", "day", "season"], cwd=sbx, capture_output=True, text=True,
                check=False,
            ).stdout  # fmt: skip
            prompt = PROMPT.format(tools=tools, context=context)
            k = 1
            while any(
                (d / "agents" / f"day{day:02d}-a{k}{x}").exists() for x in (".json", ".jsonl")
            ):
                k += 1  # never overwrite an earlier agent's record (a resumed day)
            calls_before = len((d / "actions.jsonl").read_text().splitlines())
            res = run_agent(model, sbx, prompt, d / "agents" / f"day{day:02d}-a{k}.jsonl", day)
            stats["cost_usd"] += float(res.get("total_cost_usd") or 0)
            stats["agent_turns"] += int(res.get("num_turns") or 0)
            stats["denials"] += len(res.get("permission_denials") or [])
            new_day, done = state(d)
            if done or new_day != day:
                break
            if res.get("is_error") and not res.get("timeout"):
                # an API error (usage limit, network, outage) is not the agent's doing: wait and
                # retry, never count it as an attempt or force the day; give up on the season
                # (no forced end_day) if it lasts about 7 hours (a 5-hour usage limit fits)
                made = len((d / "actions.jsonl").read_text().splitlines()) - calls_before
                if made:
                    stats.setdefault("limit_interrupted_days", []).append(day)
                stats["limit_waits"] = stats.get("limit_waits", 0) + 1
                infra_waits += 1
                stats_file.write_text(json.dumps(stats))
                err = str(res.get("result", ""))[:120].replace("\n", " ")
                log(f"{d.name} day {day}: API error ({made} calls made), waiting: {err}")
                if infra_waits > 90:
                    raise RuntimeError(f"API errors for {infra_waits} tries on day {day}")
                time.sleep(min(60 * infra_waits, 300))
                continue
            infra_waits = 0
            attempt += 1
            stats["retries"] += 1
            err = str(res.get("result", ""))[:200].replace("\n", " ")
            log(f"{d.name} day {day} attempt {attempt}: day not ended "
                f"(exit {res.get('exit_code')}, error {res.get('is_error')}): {err}")  # fmt: skip
        else:
            cli(
                "step",
                str(d),
                json.dumps({"tool": "end_day", "args": {}, "why": "automatic end_day"}),
            )
            stats["forced_end_days"].append(day)
            log(f"{d.name} day {day}: automatic end_day")
        stats_file.write_text(json.dumps(stats))
        log(f"{d.name} day {day} done (cost so far ${stats['cost_usd']:.2f})")
    stats_file.write_text(json.dumps(stats))
    traj, acts = d / "trajectory.jsonl", d / "actions.jsonl"
    if done and (not traj.exists() or traj.stat().st_mtime < acts.stat().st_mtime):
        # score, or re-score a season whose actions changed after it was scored (a rollback)
        score = cli("score", str(d))
        log(f"{d.name} SCORED")
        (d / "score.json").write_text(score)


def install_wrapper() -> None:
    """Write the day-agents' `hotel-rl-env` wrapper into the sandbox's bin directory."""
    wrapper = SANDBOX / "bin" / "hotel-rl-env"
    wrapper.parent.mkdir(parents=True, exist_ok=True)
    wrapper.write_text(WRAPPER.format(python=sys.executable))
    wrapper.chmod(0o755)


def main() -> None:
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT, help="where the seasons are written")
    ap.add_argument("--label", default="haiku")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--scenarios", nargs="*", default=PUBLIC + HELDOUT)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--max-days", type=int, default=10**6, help="days per season (testing)")
    ap.add_argument(
        "--pairs",
        nargs="*",
        default=None,
        help="scenario:seed seasons to run instead of scenarios x seeds",
    )
    args = ap.parse_args()
    ROOT = args.runs.resolve()
    ROOT.mkdir(parents=True, exist_ok=True)
    if SANDBOX.resolve().is_relative_to(REPO):
        sys.exit("BENCH_SANDBOX must be outside the repository (the day-agent must not see it)")
    install_wrapper()
    # public seasons first, seed by seed so partial results cover every scenario; then held-out
    pub = [s for s in args.scenarios if s not in HELDOUT]
    held = [s for s in args.scenarios if s in HELDOUT]
    jobs = [(s, n) for group in (pub, held) for n in args.seeds for s in group]
    if args.pairs:
        jobs = [(x.split(":")[0], int(x.split(":")[1])) for x in args.pairs]
    log(f"start: {len(jobs)} seasons, {args.workers} workers, model {args.model}")
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {
            ex.submit(season, s, n, args.label, args.model, args.max_days): (s, n) for s, n in jobs
        }
        for f, (s, n) in futs.items():
            try:
                f.result()
            except Exception as e:  # keep the other seasons going
                log(f"{s} s{n} FAILED: {type(e).__name__}: {e}")
    log("all seasons finished")
    sys.exit(0)


if __name__ == "__main__":
    main()
