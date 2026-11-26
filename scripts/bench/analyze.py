"""Analysis of the Claude benchmark seasons (no API calls; local replays only).

`uv run python scripts/bench/analyze.py [--runs runs/v3] [--levers]` writes `<runs>/analysis.md`
(tables) and `<runs>/analysis.json` (every number, for charts). `--levers` adds the per-lever
split (each lever's raw-score contribution against the absentee's setting,
`calibrate.lever_split`; about 20 s a season).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
ROOT = REPO / "runs" / "v3"  # set from --runs in main()

from benchmark_report import collect  # noqa: E402
from calibrate import LEVERS, lever_split, trajectory_actions  # noqa: E402

from hotel_rl_env.config import load_scenario  # noqa: E402
from hotel_rl_env.scoring import baseline_results, normalise_over_seeds  # noqa: E402
from hotel_rl_env.trajectory import read_trajectory  # noqa: E402

MODELS = ["haiku", "sonnet", "opus"]
KIND = {
    **dict.fromkeys(["get_forecast", "get_performance", "get_operations", "read_inbox"], "lookup"),
    **dict.fromkeys(
        [
            "set_prices",
            "set_overbooking",
            "set_headcount",
            "set_marketing_budget",
            "respond_to_event",
        ],
        "decision",
    ),  # fmt: skip
    **dict.fromkeys(["write_note", "read_notes", "read_logbook"], "memory"),
    "end_day": "end_day",
}


def norm(x: float, none: float, oracle: float) -> float:
    return (x - none) / (oracle - none)


def season_detail(label: str, row: dict, scenario: str, levers: bool) -> dict:
    d = ROOT / f"{label}-{scenario}-s{row['seed']}"
    recs = read_trajectory(d / "trajectory.jsonl")
    end = recs[-1]
    acts = [json.loads(x) for x in (d / "actions.jsonl").read_text().splitlines() if x.strip()]
    days = sum(1 for r in recs if r.get("type") == "day_end")
    by_tool = Counter(a.get("tool") for a in acts)
    by_kind = Counter(KIND.get(t, "other") for t in by_tool.elements())
    stats = json.loads((d / "bench_stats.json").read_text())
    diag = end["diagnostics"]
    base = baseline_results(scenario, row["seed"])
    out = {
        "model": label, "scenario": scenario, "seed": row["seed"], "days": days,
        "normalised": row["normalised"], "raw": row["raw"],
        "heuristic_normalised": norm(row["heuristic"], row["none"], row["oracle"]),
        "occupancy": diag["occupancy_avg"], "adr": diag["adr"], "revpar": diag["revpar"],
        "walked": diag["walked"], "out_of_order_room_nights": diag["out_of_order_room_nights"],
        "events_answered": diag["events_answered"], "events_expired": diag["events_expired"],
        "invalid_actions": diag["invalid_actions"], "notes_written": diag["notes_written"],
        "calls": len(acts), "calls_per_day": len(acts) / days,
        "by_kind_per_day": {k: v / days for k, v in by_kind.items()},
        "by_tool": dict(by_tool),
        "cost_usd": stats.get("cost_usd"), "denials": stats.get("denials"),
        "agent_turns": stats.get("agent_turns"), "retries": stats.get("retries"),
        "forced_end_days": stats.get("forced_end_days"),
        "baselines": {
            k: {"raw": r.raw, "occupancy": r.diagnostics["occupancy_avg"],
                "adr": r.diagnostics["adr"], "walked": r.diagnostics["walked"]}
            for k, r in base.items()
        },
    }  # fmt: skip
    if levers:
        out["levers"] = lever_split(load_scenario(scenario), row["seed"], trajectory_actions(recs))
    return out


def main() -> None:
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT)
    ap.add_argument("--levers", action="store_true")
    args = ap.parse_args()
    ROOT = args.runs.resolve()
    seasons: list[dict] = []
    summary: dict[str, dict[str, dict]] = {}
    for label in MODELS:
        rows, _unfinished, _stale, _unscored = collect(ROOT, label)
        for scenario, rs in rows.items():
            rs = sorted(rs, key=lambda r: r["seed"])
            raws, nones, oracles = (
                [r["raw"] for r in rs],
                [r["none"] for r in rs],
                [r["oracle"] for r in rs],
            )
            heur = [r["heuristic"] for r in rs]
            if len(rs) >= 2:
                a, a_se = normalise_over_seeds(raws, nones, oracles)
                h, h_se = normalise_over_seeds(heur, nones, oracles)
            else:
                a, a_se = rs[0]["normalised"], None
                h, h_se = norm(heur[0], nones[0], oracles[0]), None
            summary.setdefault(scenario, {})[label] = {
                "seeds": [r["seed"] for r in rs], "per_seed": [r["normalised"] for r in rs],
                "ratio": a, "se": a_se, "heuristic_ratio": h, "heuristic_se": h_se,
            }  # fmt: skip
            for r in rs:
                seasons.append(season_detail(label, r, scenario, args.levers))
                print(f"{label} {scenario} s{r['seed']} done", file=sys.stderr)

    md = [
        "# runs/v3 analysis",
        "",
        "Normalised score: 0 = do-nothing, 1 = oracle (same season).",
        "",
    ]
    md += ["## Score by model (ratio of mean gains over the seeds, SE)", "",
           "| Scenario | Model | Seeds | Per seed | Model (SE) | Heuristic, same seeds |",
           "|---|---|---|---|---|---|"]  # fmt: skip
    for sc in sorted(summary):
        for label in MODELS:
            s = summary[sc].get(label)
            if not s:
                continue
            se = f" ({s['se']:.3f})" if s["se"] is not None else " (1 seed)"
            md.append(
                f"| {sc} | {label} | {len(s['seeds'])} | "
                + ", ".join(f"{x:.2f}" for x in s["per_seed"])
                + f" | {s['ratio']:.3f}{se} | {s['heuristic_ratio']:.3f} |"
            )
    md += [
        "",
        "## Same season (seed 1000): every model against the baselines",
        "",
        "| Scenario | Haiku | Sonnet | Opus | Heuristic | Oracle |",
        "|---|---|---|---|---|---|",
    ]
    for sc in sorted(summary):
        cells = []
        for label in MODELS:
            x = next((s for s in seasons if s["model"] == label and s["scenario"] == sc
                      and s["seed"] == 1000), None)  # fmt: skip
            cells.append(f"{x['normalised']:.3f}" if x else "-")
        h = next((s["heuristic_normalised"] for s in seasons if s["scenario"] == sc
                  and s["seed"] == 1000), None)  # fmt: skip
        md.append(f"| {sc} | " + " | ".join(cells) + f" | {h:.3f} | 1.000 |")
    md += ["", "## Behaviour per season", "",
           "| Model | Scenario | Seed | Score | Occ | ADR ₹ | Walked | OOO rn | Events ans/exp | "
           "Calls/day (look/dec/mem) | Denied | Cost $ |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for s in sorted(seasons, key=lambda s: (s["scenario"], MODELS.index(s["model"]), s["seed"])):
        k = s["by_kind_per_day"]
        md.append(
            f"| {s['model']} | {s['scenario']} | {s['seed']} | {s['normalised']:.2f} | "
            f"{s['occupancy']:.0%} | {s['adr']:,.0f} | {s['walked']} | "
            f"{s['out_of_order_room_nights']} | {s['events_answered']}/{s['events_expired']} | "
            f"{s['calls_per_day']:.1f} ({k.get('lookup', 0):.1f}/{k.get('decision', 0):.1f}/"
            f"{k.get('memory', 0):.1f}) | {s['denials']} | {s['cost_usd']:.2f} |"
        )
    md += [
        "",
        "## Baselines on the same seasons",
        "",
        "| Scenario | Seed | Policy | Occ | ADR ₹ | Walked |",
        "|---|---|---|---|---|---|",
    ]
    seen = set()
    for s in sorted(seasons, key=lambda s: (s["scenario"], s["seed"])):
        if (s["scenario"], s["seed"]) in seen:
            continue
        seen.add((s["scenario"], s["seed"]))
        for pol, b in s["baselines"].items():
            md.append(f"| {s['scenario']} | {s['seed']} | {pol} | {b['occupancy']:.0%} | "
                      f"{b['adr']:,.0f} | {b['walked']} |")  # fmt: skip
    if args.levers:
        md += ["", "## Lever split (₹ of raw score against the absentee's setting)", "",
               "| Model | Scenario | Seed | " + " | ".join(LEVERS) + " | total |",
               "|---|---|---|" + "---|" * (len(LEVERS) + 1)]  # fmt: skip
        for s in sorted(
            seasons, key=lambda s: (s["scenario"], MODELS.index(s["model"]), s["seed"])
        ):
            lv = s["levers"]
            md.append(f"| {s['model']} | {s['scenario']} | {s['seed']} | "
                      + " | ".join(f"{lv[x]:,.0f}" for x in LEVERS)
                      + f" | {lv['total_vs_absentee']:,.0f} |")  # fmt: skip
    totals = {
        label: {
            "seasons": sum(1 for s in seasons if s["model"] == label),
            "cost_usd": sum(s["cost_usd"] or 0 for s in seasons if s["model"] == label),
            "mean_normalised": statistics.fmean(
                [s["normalised"] for s in seasons if s["model"] == label] or [float("nan")]
            ),
        }
        for label in MODELS
    }
    md += [
        "",
        "## Totals",
        "",
        "| Model | Seasons | Mean per-season score | Notional cost $ |",
        "|---|---|---|---|",
    ]
    for label, t in totals.items():
        md.append(
            f"| {label} | {t['seasons']} | {t['mean_normalised']:.3f} | {t['cost_usd']:.2f} |"
        )
    (ROOT / "analysis.md").write_text("\n".join(md) + "\n")
    (ROOT / "analysis.json").write_text(
        json.dumps({"summary": summary, "seasons": seasons, "totals": totals}, indent=1)
    )
    print("\n".join(md))


if __name__ == "__main__":
    main()
