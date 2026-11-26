"""Readable day-by-day traces of the benchmark's day-agents (no API calls).

`uv run python scripts/bench/traces.py [--runs runs/v3] [SEASON_DIR ...]` writes
`<season>/trace.md` for each season (all seasons in the runs directory when none is named): per
day and agent attempt, the agent's thinking summaries, its text, each tool call (the JSON it
sent, including its `why`) with the result it read (shortened), denied commands, and the
end-of-agent record (cost, turns). Agents that hit an API error before any call (usage-limit
waits) are counted in the next day header, not shown. Days recorded before full transcripts were
switched on (`agents/*.json`) show only the final result record; their calls are still in
`actions.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "runs" / "v3"
RESULT_CHARS = 600  # tool results are long (forecasts); keep the head


def call_json(cmd: str) -> str:
    m = re.search(r"play step season '(.*)'\s*$", cmd, re.S)
    return m.group(1) if m else cmd


def render_jsonl(path: Path) -> list[str]:
    out: list[str] = []
    for line in path.read_text().splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        t = m.get("type")
        if t == "assistant":
            for b in m["message"]["content"]:
                if b.get("type") == "thinking" and b.get("thinking"):
                    out.append("> **thinking:** " + b["thinking"].replace("\n", "\n> "))
                elif b.get("type") == "text" and b.get("text", "").strip():
                    out.append("**says:** " + b["text"].strip())
                elif b.get("type") == "tool_use":
                    out.append("**call:** `" + call_json(b["input"].get("command", "")) + "`")
        elif t == "user":
            content = m["message"]["content"]
            if isinstance(content, list):
                for c in content:
                    if c.get("type") == "tool_result":
                        text = c.get("content")
                        if isinstance(text, list):
                            text = "\n".join(x.get("text", "") for x in text if isinstance(x, dict))
                        text = str(text or "")
                        short = text[:RESULT_CHARS] + (" …" if len(text) > RESULT_CHARS else "")
                        out.append("```\n" + short + "\n```")
        elif t == "result":
            denied = m.get("permission_denials") or []
            for dnl in denied:
                out.append(
                    "**denied:** `" + dnl.get("tool_input", {}).get("command", "")[:300] + "`"
                )
            cost = m.get("total_cost_usd") or 0
            out.append(
                f"*end of agent: turns {m.get('num_turns')}, cost ${cost:.4f}, "
                f"error {m.get('is_error')}*"
            )
    return out


def api_wait(path: Path) -> bool:
    """An agent that hit an API error (usage limit, network) before making any call."""
    calls, err = 0, False
    for line in path.read_text().splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if m.get("type") == "assistant":
            calls += sum(1 for b in m["message"]["content"] if b.get("type") == "tool_use")
        elif m.get("type") == "result":
            err = bool(m.get("is_error"))
    return err and calls == 0


def render_json(path: Path) -> list[str]:
    try:
        m = json.loads(path.read_text())
    except ValueError:
        return ["*(unreadable record)*"]
    return [
        "*(final result only; this day ran before full transcripts were recorded)*",
        "**summary:** " + str(m.get("result", "")).strip(),
        f"*turns {m.get('num_turns')}, cost ${m.get('total_cost_usd') or 0:.4f}*",
    ]


def season(d: Path) -> None:
    def order(p: Path) -> tuple[int, int]:  # numeric: a10 after a9
        day, attempt = p.stem.split("-")
        return int(day[3:]), int(attempt[1:])

    files = sorted((d / "agents").glob("day*.json*"), key=order)
    if not files:
        return
    meta = json.loads((d / "meta.json").read_text())
    lines = [f"# Trace: {d.name}", "", f"Scenario {meta['scenario']}, seed {meta['seed']}.", ""]
    score = d / "score.json"
    if score.exists():
        s = json.loads(score.read_text())
        walked = s["diagnostics"].get("walked")
        lines += [f"Final normalised score {s.get('normalised'):.3f}; walked {walked}.", ""]
    waits = 0
    for f in files:
        if f.suffix == ".jsonl" and api_wait(f):
            waits += 1  # the orchestrator waited and retried; not an attempt
            continue
        day, attempt = f.stem.split("-")
        note = f"; after {waits} API-error waits" if waits else ""
        waits = 0
        lines += [f"## {day.replace('day', 'Day ')} (agent {attempt[1:]}{note})", ""]
        body = render_jsonl(f) if f.suffix == ".jsonl" else render_json(f)
        lines += [x + "\n" for x in body]
    (d / "trace.md").write_text("\n".join(lines))
    print(f"{d.name}: {len(files)} agent records -> trace.md")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT)
    ap.add_argument("seasons", nargs="*", type=Path)
    args = ap.parse_args()
    dirs = args.seasons or sorted(
        p for p in args.runs.glob("*-*-s*") if p.is_dir() and (p / "agents").exists()
    )
    for d in dirs:
        season(d)


if __name__ == "__main__":
    main()
