"""Aggregate scored `hotel-rl-env play` seasons into a benchmark table.

`uv run python scripts/benchmark_report.py runs/v3 [--label sonnet]` reads every
`<root>/<label>-<scenario>-s<seed>/trajectory.jsonl` with an `episode_end` record and prints, per
scenario, each seed's normalised score and the scenario's `normalise_over_seeds` (the ratio of
mean gains with its SE) for the agent and for the heuristic on the same seeds. Skipped and listed:
unfinished seasons; seasons that finished but have no score (a scoring error, or an aborted run);
and stale ones, played under other mechanics (`config.SIM_VERSION`) or an older text version
(`config.TEXT_VERSION`; a season from before a version was recorded counts as version 1), since
their baselines or the information the agent read differ.
"""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict
from pathlib import Path

from hotel_rl_env.config import SIM_VERSION, TEXT_VERSION
from hotel_rl_env.scoring import normalise_over_seeds
from hotel_rl_env.trajectory import read_trajectory, sim_version, text_version


def collect(
    root: Path, label: str
) -> tuple[dict[str, list[dict]], list[str], list[str], list[str]]:
    """Per scenario, one row per scored season; plus the unfinished, the stale and the unscored
    directories."""
    rows: dict[str, list[dict]] = defaultdict(list)
    unfinished: list[str] = []
    stale: list[str] = []
    unscored: list[str] = []
    for d in sorted(root.glob(f"{label}-*-s*")):
        traj = d / "trajectory.jsonl"
        recs = read_trajectory(traj) if traj.exists() else []
        end = next((r for r in reversed(recs) if r.get("type") == "episode_end"), None)
        if not recs or end is None:
            unfinished.append(d.name)
            continue
        meta = recs[0]
        if sim_version(meta) != SIM_VERSION or text_version(meta) != TEXT_VERSION:
            stale.append(d.name)
            continue
        if not end.get("baselines"):  # a scoring error or an aborted run
            unscored.append(d.name)
            continue
        b = end["baselines"]
        rows[meta["scenario"]].append(
            {
                "seed": int(meta["seed"]),
                "raw": float(end["raw"]),
                "none": float(b["do_nothing"]),
                "heuristic": float(b["heuristic"]),
                "oracle": float(b["oracle"]),
                "normalised": float(end["normalised"]),
                "walked": end.get("diagnostics", {}).get("walked"),
            }
        )
    return rows, unfinished, stale, unscored


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate scored play seasons.")
    ap.add_argument("root", type=Path)
    ap.add_argument("--label", default="sonnet")
    args = ap.parse_args()
    rows, unfinished, stale, unscored = collect(args.root, args.label)
    print("| Scenario | Seeds | Per-seed normalised | Agent (ratio, SE) | Heuristic (same seeds) |")
    print("|---|---|---|---|---|")
    for name in sorted(rows):
        rs = sorted(rows[name], key=lambda r: r["seed"])
        per = ", ".join(f"{r['normalised']:.2f}" for r in rs)
        seeds = ", ".join(str(r["seed"]) for r in rs)
        nones, oracles = [r["none"] for r in rs], [r["oracle"] for r in rs]
        if len(rs) >= 2:
            a, a_se = normalise_over_seeds([r["raw"] for r in rs], nones, oracles)
            h, h_se = normalise_over_seeds([r["heuristic"] for r in rs], nones, oracles)
            agent, heur = f"{a:.3f} ({a_se:.3f})", f"{h:.3f} ({h_se:.3f})"
        else:
            agent, heur = f"{rs[0]['normalised']:.3f} (1 seed)", "n/a"
        print(f"| {name} | {seeds} | {per} | {agent} | {heur} |")
    if rows:
        allper = [r["normalised"] for rs in rows.values() for r in rs]
        print(
            f"\nSeasons: {len(allper)}; mean per-season normalised {statistics.fmean(allper):.3f}"
        )
    if unfinished:
        print("Unfinished (skipped): " + ", ".join(unfinished))
    if unscored:
        print("Finished but not scored (skipped): " + ", ".join(unscored))
    if stale:
        print(
            f"Played under another sim version than {SIM_VERSION} or older text than version "
            f"{TEXT_VERSION} (skipped): " + ", ".join(stale)
        )


if __name__ == "__main__":
    main()
