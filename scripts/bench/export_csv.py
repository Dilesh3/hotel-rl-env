"""The CSV files behind the benchmark charts (no API calls; local replays).

`uv run python scripts/bench/export_csv.py OUT_DIR [--runs runs/v3]` reads `<runs>/analysis.json`
(from `analyze.py --levers`) and `<runs>/walks.json` (from `walks.py`) and writes to OUT_DIR:
- `seasons.csv`: one row per season (scores, behaviour, cost, lever split in lakh rupees);
- `summary.csv`: each model's score over its seeds per scenario (ratio of mean gains, SE);
- `timeseries.csv`: the running score day by day on the seed-1000 seasons, for each model, the
  heuristic, the oracle and do-nothing ((cumulative reward - do-nothing's) / the oracle's season
  gain, so each line ends at the season's score);
- `walks.csv`: guests walked per season, and how many were premium guests walked while standard
  rooms were free.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from hotel_rl_env.env import HotelEnv
from hotel_rl_env.policies.base import DoNothingPolicy, Policy
from hotel_rl_env.policies.heuristic import HeuristicPolicy
from hotel_rl_env.policies.oracle import OraclePolicy

ROOT = Path(__file__).resolve().parents[2] / "runs" / "v3"
MODELS = ["haiku", "sonnet", "opus"]
SCENARIOS = [
    "goa_boutique_offseason",
    "nagpur_aging_property",
    "udaipur_resort_peak",
    "delhi_city_conference",
]
LEVERS = ["prices", "overbooking", "headcount", "marketing", "groups", "complaints"]


def lakh(x: float) -> float:
    return round(x / 1e5, 2)


def write(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def seasons_csv(a: dict[str, Any], out: Path) -> None:
    header = [
        "model", "scenario", "seed", "score", "heuristic", "occupancy_pct", "adr_inr", "walked",
        "calls_per_day", "lookups_per_day", "decisions_per_day", "memory_per_day", "denied_calls",
        "cost_usd", *[f"{x}_lakh" for x in LEVERS], "total_lakh", "raw_inr", "do_nothing_inr",
        "heuristic_inr", "oracle_inr",
    ]  # fmt: skip
    rows = []
    for s in sorted(
        a["seasons"], key=lambda s: (s["scenario"], MODELS.index(s["model"]), s["seed"])
    ):
        k, lv, b = s["by_kind_per_day"], s["levers"], s["baselines"]
        rows.append([
            s["model"], s["scenario"], s["seed"], round(s["normalised"], 3),
            round(s["heuristic_normalised"], 3), round(100 * s["occupancy"], 1), round(s["adr"]),
            s["walked"], round(s["calls_per_day"], 2), round(k.get("lookup", 0), 2),
            round(k.get("decision", 0), 2), round(k.get("memory", 0), 2), s["denials"],
            round(s["cost_usd"], 2), *[lakh(lv[x]) for x in LEVERS], lakh(lv["total_vs_absentee"]),
            round(s["raw"]), round(b["do_nothing"]["raw"]), round(b["heuristic"]["raw"]),
            round(b["oracle"]["raw"]),
        ])  # fmt: skip
    write(out / "seasons.csv", header, rows)


def summary_csv(a: dict[str, Any], out: Path) -> None:
    rows = []
    for sc, by in sorted(a["summary"].items()):
        for m in MODELS:
            if m in by:
                s = by[m]
                rows.append([
                    sc, m, len(s["seeds"]), " ".join(f"{x:.2f}" for x in s["per_seed"]),
                    round(s["ratio"], 3), "" if s["se"] is None else round(s["se"], 3),
                    round(s["heuristic_ratio"], 3),
                ])  # fmt: skip
    header = ["scenario", "model", "seeds", "per_seed", "ratio", "se", "heuristic_ratio"]
    write(out / "summary.csv", header, rows)


def policy_days(policy: Policy, scenario: str, seed: int) -> list[float]:
    """Each day's reward of a baseline policy (the last day includes the terminal value)."""
    env = HotelEnv(scenario)
    obs, _ = env.reset(seed)
    days: list[float] = []
    done, acc = False, 0.0
    while not done:
        day = env.sim.state.day
        obs, reward, done, _, _ = env.step(policy.act(obs, env))
        acc += reward
        if done or env.sim.state.day != day:
            days.append(acc)
            acc = 0.0
    return days


def agent_days(path: Path) -> list[float]:
    """Each day's reward of a recorded season (its trajectory's step rewards, summed by day)."""
    out: dict[int, float] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("type") == "step":
                out[int(r["day"])] = out.get(int(r["day"]), 0.0) + float(r.get("reward") or 0)
    return [out.get(d, 0.0) for d in range(max(out) + 1)]


def timeseries_csv(root: Path, out: Path, seed: int = 1000) -> None:
    rows = []
    for sc in SCENARIOS:
        series = {
            "do_nothing": policy_days(DoNothingPolicy(), sc, seed),
            "heuristic": policy_days(HeuristicPolicy(), sc, seed),
            "oracle": policy_days(OraclePolicy(), sc, seed),
        }
        for m in MODELS:
            t = root / f"{m}-{sc}-s{seed}" / "trajectory.jsonl"
            if t.exists():
                series[m] = agent_days(t)
        dn = series["do_nothing"]
        gap = sum(series["oracle"]) - sum(dn)
        for name, days in series.items():
            assert len(days) == len(dn), (sc, name, len(days), len(dn))
            cum = cum_dn = 0.0
            for d, (r, r0) in enumerate(zip(days, dn, strict=True)):
                cum += r
                cum_dn += r0
                rows.append([sc, name, d, round(cum / 1e5, 3), round((cum - cum_dn) / gap, 4)])
    header = ["scenario", "policy", "day", "cum_reward_lakh", "cum_score"]
    write(out / "timeseries.csv", header, rows)


def walks_csv(root: Path, out: Path) -> None:
    rows = []
    for r in json.loads((root / "walks.json").read_text()):
        policy, rest = r["season"].split("-", 1)
        scenario, seed = rest.rsplit("-s", 1)
        rows.append([
            policy, scenario, int(seed), r["walked"], r["premium_walked"],
            r["premium_walked_with_free_standard"],
        ])  # fmt: skip
    header = ["policy", "scenario", "seed", "walked", "premium_walked",
              "premium_walked_standard_free"]  # fmt: skip
    write(out / "walks.csv", header, rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--runs", type=Path, default=ROOT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    a = json.loads((args.runs / "analysis.json").read_text())
    seasons_csv(a, args.out)
    summary_csv(a, args.out)
    walks_csv(args.runs, args.out)
    timeseries_csv(args.runs, args.out)
    print(f"wrote seasons, summary, walks and timeseries CSVs to {args.out}")


if __name__ == "__main__":
    main()
