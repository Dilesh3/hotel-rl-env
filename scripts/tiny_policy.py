"""A tiny learned GM: the frozen heuristic plus 20 learned numbers (CPU only, numpy only).

    uv run python scripts/tiny_policy.py train [--out runs/tiny] [--gens 50] [--workers 8]
    uv run python scripts/tiny_policy.py evaluate [--weights runs/tiny/weights.json] [--heldout]

The model. Each of the heuristic's decision rules (`policies/heuristic.py`, frozen) gets a small
linear adjustment `a` of public features of the day and the night (each group's first weight is
a bias):
- prices: the heuristic's BAR multiplier x exp(0.2 a), from the night's forecast occupancy, its
  lead time and the season's progress;
- overbooking: + 3 a rooms on each night (the same features), within the cap;
- marketing: x exp(0.5 a), from the fortnight's forecast occupancy and the season's progress;
- headcount: + round(2 a) FTE per department, from the season's progress (a positive offset also
  lets maintenance act before its week of repair history);
- groups: a block is worth 0.3 a x its room revenue more, from the block's forecast occupancy;
- refunds: x exp(0.5 a).
With every weight at 0 the policy is exactly the heuristic (`tests/test_tiny_policy.py`), so
training starts from the heuristic and learns corrections to it. It reads only the heuristic's
`DayContext` (the public views), never `oracle_view`.

Training: evolution strategies (antithetic Gaussian perturbations, centred ranks, Adam). Each
generation scores every candidate on the same batch of seasons (common random numbers). The
fitness is the normalised score gained over the heuristic on the same season: (raw - heuristic)
/ the season's gap (oracle - do-nothing, `scoring.gap`). The seasons follow a fixed
split: training on generated variants of the public templates with seeds 0-999,
the weights kept by their score on other variants (dev), evaluation on the public scenarios with
seeds 1000 and up.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hotel_rl_env.config import list_scenarios
from hotel_rl_env.episode import EpisodeResult
from hotel_rl_env.policies.heuristic import (
    MARKETING_NIGHTS,
    PRICE_NIGHTS,
    REFUND_SHARE,
    DayContext,
    HeuristicPolicy,
    complaint_tone,
    gst_snap,
    price_multiplier,
)
from hotel_rl_env.policies.runner import run_policy
from hotel_rl_env.scoring import baseline_results, gap, normalise, normalise_over_seeds

REPO = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------- the model

GROUPS: dict[str, tuple[str, ...]] = {
    "price": ("bias", "night_occupancy", "lead", "season_progress"),
    "overbook": ("bias", "night_occupancy", "lead", "season_progress"),
    "marketing": ("bias", "fortnight_occupancy", "season_progress"),
    "housekeeping": ("bias", "season_progress"),
    "front_desk": ("bias", "season_progress"),
    "maintenance": ("bias", "season_progress"),
    "groups": ("bias", "block_occupancy"),
    "refunds": ("bias",),
}
LEVERS: dict[str, tuple[str, ...]] = {  # the weight groups behind each lever (for ablations)
    "prices": ("price",),
    "overbooking": ("overbook",),
    "marketing": ("marketing",),
    "headcount": ("housekeeping", "front_desk", "maintenance"),
    "groups": ("groups",),
    "complaints": ("refunds",),
}


def _slices() -> dict[str, slice]:
    out, i = {}, 0
    for name, feats in GROUPS.items():
        out[name] = slice(i, i + len(feats))
        i += len(feats)
    return out


SLICES = _slices()
N_WEIGHTS = sum(len(f) for f in GROUPS.values())

OCC_CENTRE = 0.8  # occupancy features are centred here
PRICE_SCALE = 0.2  # log price multiplier per unit of output
OVERBOOK_SCALE = 3.0  # rooms per unit
MARKETING_SCALE = 0.5  # log budget multiplier per unit
HEADCOUNT_SCALE = 2.0  # FTE per unit
HEADCOUNT_MAX_OFFSET = 4  # FTE either way
GROUP_SCALE = 0.3  # share of the block's room revenue per unit
REFUND_SCALE = 0.5  # log refund multiplier per unit
LOG_CLIP = 1.0  # every multiplier stays within exp(-1)..exp(1); the group shift within 1x revenue

# The trained weights (generation 45 of `train` with its defaults, rounded).
# All zeros would be the heuristic.
# fmt: off
TRAINED: tuple[float, ...] = (
    -0.606, 1.448, -0.251, -0.099,  # price: bias, night occupancy, lead, season progress
    -0.623, 0.005, 0.173, -0.479,   # overbook: the same
    1.174, 0.421, -0.541,           # marketing: bias, fortnight occupancy, season progress
    -0.203, 0.519,                  # housekeeping: bias, season progress
    -0.362, 0.399,                  # front_desk
    1.204, 0.156,                   # maintenance
    0.080, 0.511,                   # groups: bias, block occupancy
    -0.447,                         # refunds: bias
)
# fmt: on


def _clip(x: float, bound: float = LOG_CLIP) -> float:
    return max(-bound, min(bound, x))


class TinyPolicy(HeuristicPolicy):
    """The heuristic with learned adjustments to each rule (module docstring)."""

    name = "tiny"

    def __init__(self, weights: Sequence[float] | np.ndarray | None = None) -> None:
        w = np.zeros(N_WEIGHTS) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != (N_WEIGHTS,):
            raise ValueError(f"need {N_WEIGHTS} weights, got shape {w.shape}")
        self.w = w
        self._progress = 0.0
        self._fortnight_occ = 0.0
        super().__init__()

    def _out(self, group: str, *features: float) -> float:
        return float(np.dot(self.w[SLICES[group]], np.array((1.0, *features))))

    def plan_day(self, ctx: DayContext) -> list[dict]:
        self._progress = ctx.day / ctx.horizon - 0.5
        nights = ctx.nights(MARKETING_NIGHTS)
        occ = sum(ctx.occupancy(n) for n in nights) / len(nights) if nights else OCC_CENTRE
        self._fortnight_occ = occ - OCC_CENTRE
        return super().plan_day(ctx)

    def _night(self, ctx: DayContext, night: int) -> tuple[float, float, float]:
        return ctx.occupancy(night) - OCC_CENTRE, (night - ctx.day) / PRICE_NIGHTS, self._progress

    # ---- prices: the heuristic's rule with a learned multiplier on its step

    def target_bar(self, ctx: DayContext, night: int) -> float:
        lo, hi = ctx.facts["bar_bounds"]
        occ = ctx.occupancy(night)
        adj = math.exp(_clip(PRICE_SCALE * self._out("price", *self._night(ctx, night))))
        bar = gst_snap(
            round(ctx.comp_rate(night) * price_multiplier(occ) * adj), ctx.facts["tax"], occ
        )
        return float(min(hi, max(lo, bar)))

    # ---- overbooking

    def overbook_target(self, ctx: DayContext, night: int) -> int:
        base = super().overbook_target(ctx, night)
        add = OVERBOOK_SCALE * self._out("overbook", *self._night(ctx, night))
        return max(0, min(int(ctx.facts["overbook_cap_rooms"]), round(base + add)))

    # ---- marketing

    def marketing_target(self, ctx: DayContext) -> float:
        base = super().marketing_target(ctx)
        a = self._out("marketing", self._fortnight_occ, self._progress)
        mult = math.exp(_clip(MARKETING_SCALE * a))
        return float(min(ctx.facts["marketing_max_daily"], max(0, round(base * mult))))

    # ---- headcount

    def _headcount_offset(self, department: str) -> int:
        a = HEADCOUNT_SCALE * self._out(department, self._progress)
        return round(_clip(a, HEADCOUNT_MAX_OFFSET))

    def headcount_target(self, ctx: DayContext, department: str) -> int:
        n = super().headcount_target(ctx, department) + self._headcount_offset(department)
        return max(0, min(int(ctx.facts["headcount_max"]), n))

    def headcount_ready(self, ctx: DayContext, department: str) -> bool:
        return super().headcount_ready(ctx, department) or self._headcount_offset(department) > 0

    # ---- inbox

    def group_worth(self, ctx: DayContext, nights: dict[int, int], rate: float, ev: dict) -> float:
        base = super().group_worth(ctx, nights, rate, ev)
        occ = sum(ctx.occupancy(n) for n in nights) / len(nights) - OCC_CENTRE
        shift = _clip(GROUP_SCALE * self._out("groups", occ))
        return base + shift * rate * sum(nights.values())

    def on_complaint(self, ctx: DayContext, ev: dict) -> dict | None:
        """The heuristic's refund shares x a learned multiplier (at most the stay value)."""
        tone = complaint_tone(ev["text"])
        value = float(ev["params"].get("stay_value", 0.0))
        mult = math.exp(_clip(REFUND_SCALE * self._out("refunds")))
        share = min(1.0, REFUND_SHARE.get(tone, 0.0) * mult)
        amount = math.floor(share * value * 100) / 100
        if tone == "mild" or amount <= 0:
            return self._respond(ev, "apologize")
        return self._respond(ev, "refund", amount)


def describe(w: Sequence[float]) -> list[str]:
    """One line per weight group: its features and weights."""
    out = []
    for name, feats in GROUPS.items():
        vals = ", ".join(f"{f} {x:+.2f}" for f, x in zip(feats, w[SLICES[name]], strict=True))
        out.append(f"{name:13s} {vals}")
    return out


# ---------------------------------------------------------------------------- seasons

Pair = tuple[str, int]  # (scenario, seed)


def train_pairs(variants: int) -> list[Pair]:
    """Generated variants 0..variants-1 of each public template, variant n on seed n."""
    return [(f"gen:{t}:{n}", n) for t in sorted(list_scenarios()) for n in range(variants)]


def dev_pairs() -> list[Pair]:
    """Variants the training never sees (500-503), on seeds 900-903: still the training split."""
    return [(f"gen:{t}:{500 + i}", 900 + i) for t in sorted(list_scenarios()) for i in range(4)]


def _summary(r: EpisodeResult) -> dict[str, float]:
    d = r.diagnostics
    return {
        "raw": r.raw,
        "profit": r.profit,
        "terminal": r.terminal_value,
        "walked": float(d.get("walked", 0)),
        "adr": float(d.get("adr", 0)),
        "revpar": float(d.get("revpar", 0)),
    }


def _baselines(pair: Pair) -> dict[str, dict[str, float]]:
    return {k: _summary(r) for k, r in baseline_results(*pair).items()}


def _tiny(task: tuple[tuple[float, ...], str, int]) -> dict[str, float]:
    w, scenario, seed = task
    return _summary(run_policy(TinyPolicy(w), scenario, seed))


def _pool(workers: int) -> Any:
    return mp.get_context("forkserver").Pool(workers)


# ---------------------------------------------------------------------------- training


def train(args: argparse.Namespace) -> None:
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    pairs, dev = train_pairs(args.variants), dev_pairs()
    by_template: dict[str, list[Pair]] = {}
    for p in pairs:
        by_template.setdefault(p[0].split(":")[1], []).append(p)
    log = (out / "train.jsonl").open("w")
    with _pool(args.workers) as pool:
        t0 = time.perf_counter()
        refs = dict(zip(pairs + dev, pool.map(_baselines, pairs + dev, chunksize=1), strict=True))
        print(f"baselines for {len(refs)} seasons: {time.perf_counter() - t0:.0f}s", flush=True)

        def fitness(ws: Sequence[np.ndarray], batch: Sequence[Pair]) -> np.ndarray:
            """Mean normalised score gained over the heuristic, per candidate."""
            tasks = [(tuple(float(x) for x in w), sc, sd) for w in ws for sc, sd in batch]
            res = pool.map(_tiny, tasks, chunksize=1)
            f = np.empty((len(ws), len(batch)))
            for k, r in enumerate(res):
                i, j = divmod(k, len(batch))
                b = refs[batch[j]]
                g = gap(b["do_nothing"]["raw"], b["oracle"]["raw"])
                f[i, j] = (r["raw"] - b["heuristic"]["raw"]) / g
            return f.mean(axis=1)

        theta = np.zeros(N_WEIGHTS)
        m, v = np.zeros(N_WEIGHTS), np.zeros(N_WEIGHTS)
        best = {"dev": 0.0, "gen": 0, "weights": theta.tolist()}  # zeros: the heuristic, 0 by def.
        k, sigma = args.pairs, args.sigma
        for g in range(1, args.gens + 1):
            t = time.perf_counter()
            batch = [
                ps[int(i)]
                for ps in by_template.values()
                for i in rng.choice(len(ps), args.per_template, replace=False)
            ]
            eps = rng.standard_normal((k, N_WEIGHTS))
            f = fitness([theta + sigma * e for e in eps] + [theta - sigma * e for e in eps], batch)
            u = f.argsort().argsort() / (2 * k - 1) - 0.5  # centred ranks
            grad = (u[:k] - u[k:]) @ eps / (2 * k * sigma)
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad**2
            step = (m / (1 - 0.9**g)) / (np.sqrt(v / (1 - 0.999**g)) + 1e-8)
            theta = theta + args.lr * step - args.lr * args.decay * theta
            rec: dict[str, Any] = {
                "gen": g,
                "secs": round(time.perf_counter() - t, 1),
                "batch_mean": round(float(f.mean()), 4),
                "batch_best": round(float(f.max()), 4),
                "weights": [round(float(x), 4) for x in theta],
            }
            if g % args.dev_every == 0 or g == args.gens:
                rec["dev"] = round(float(fitness([theta], dev)[0]), 4)
                if rec["dev"] > best["dev"]:
                    best = {"dev": rec["dev"], "gen": g, "weights": theta.tolist()}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            dev_txt = f"  dev {rec['dev']:+.4f}" if "dev" in rec else ""
            print(
                f"gen {g:3d}  {rec['secs']:5.1f}s  candidates mean {rec['batch_mean']:+.4f}"
                f"  best {rec['batch_best']:+.4f}{dev_txt}",
                flush=True,
            )
    result = {
        "weights": best["weights"],
        "dev_gain": best["dev"],
        "gen": best["gen"],
        "final_weights": theta.tolist(),
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "groups": GROUPS,
    }
    (out / "weights.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"kept generation {best['gen']} (dev gain {best['dev']:+.4f}) -> {out / 'weights.json'}")
    print("\n".join(describe(best["weights"])))


# ---------------------------------------------------------------------------- evaluation


def evaluate(args: argparse.Namespace) -> None:
    w = json.loads(args.weights.read_text())["weights"] if args.weights else list(TRAINED)
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    public = list_scenarios()
    if args.heldout:  # scores only, once per finished policy
        scenarios = [n for n in list_scenarios(include_heldout=True) if n not in public]
    else:
        scenarios = sorted(public)
    pairs = [(sc, s) for sc in scenarios for s in seeds]
    variants: dict[str, list[float]] = {"tiny": list(w)}
    for lever, groups in LEVERS.items():
        wl = list(w)
        for grp in groups:
            for i in range(SLICES[grp].start, SLICES[grp].stop):
                wl[i] = 0.0
        variants[f"without {lever}"] = wl
    with _pool(args.workers) as pool:
        base = dict(zip(pairs, pool.map(_baselines, pairs, chunksize=1), strict=True))
        runs = {}
        for name, wv in variants.items():
            tasks = [(tuple(wv), sc, s) for sc, s in pairs]
            runs[name] = dict(zip(pairs, pool.map(_tiny, tasks, chunksize=1), strict=True))

    report: dict[str, Any] = {"weights": list(w), "seeds": seeds, "scenarios": {}}
    lines = [
        f"Seeds {seeds[0]}-{seeds[-1]} (ratio of mean gains, SE in brackets).",
        "",
        "| Scenario | Tiny | Heuristic | Tiny - heuristic | Seed 1000: tiny, heuristic "
        "| Walked a season: tiny, heuristic |",
        "|---|---|---|---|---|---|",
    ]
    for sc in scenarios:
        ps = [(sc, s) for s in seeds]
        nones = [base[p]["do_nothing"]["raw"] for p in ps]
        oracles = [base[p]["oracle"]["raw"] for p in ps]
        heur = [base[p]["heuristic"]["raw"] for p in ps]
        mean_gap = gap(statistics.fmean(nones), statistics.fmean(oracles))
        row: dict[str, Any] = {}
        for name in variants:
            raws = [runs[name][p]["raw"] for p in ps]
            ratio, se = normalise_over_seeds(raws, nones, oracles)
            diff = [r - h for r, h in zip(raws, heur, strict=True)]
            row[name] = {
                "ratio": ratio,
                "se": se,
                "vs_heuristic": statistics.fmean(diff) / mean_gap,
                "vs_heuristic_se": statistics.stdev(diff) / math.sqrt(len(diff)) / mean_gap,
            }
        h_ratio, h_se = normalise_over_seeds(heur, nones, oracles)
        row["heuristic"] = {"ratio": h_ratio, "se": h_se}
        first = (sc, seeds[0])
        b0 = base[first]
        row["seed0"] = {
            "tiny": normalise(
                runs["tiny"][first]["raw"], b0["do_nothing"]["raw"], b0["oracle"]["raw"]
            )[0],
            "heuristic": normalise(
                b0["heuristic"]["raw"], b0["do_nothing"]["raw"], b0["oracle"]["raw"]
            )[0],
        }
        row["walked"] = {
            "tiny": statistics.fmean(runs["tiny"][p]["walked"] for p in ps),
            "heuristic": statistics.fmean(base[p]["heuristic"]["walked"] for p in ps),
        }
        report["scenarios"][sc] = row
        t, h = row["tiny"], row["heuristic"]
        lines.append(
            f"| `{sc}` | {t['ratio']:.2f} ({t['se']:.2f}) | {h['ratio']:.2f} ({h['se']:.2f}) "
            f"| {t['vs_heuristic']:+.3f} ({t['vs_heuristic_se']:.3f}) "
            f"| {row['seed0']['tiny']:.2f}, {row['seed0']['heuristic']:.2f} "
            f"| {row['walked']['tiny']:.1f}, {row['walked']['heuristic']:.1f} |"
        )
    lines += [
        "",
        "Ablation: the gain over the heuristic with one lever's weights set to 0.",
        "",
        "| Scenario | All levers | " + " | ".join(f"w/o {lv}" for lv in LEVERS) + " |",
        "|---|---|" + "---|" * len(LEVERS),
    ]
    for sc in scenarios:
        row = report["scenarios"][sc]
        cells = [f"{row[f'without {lv}']['vs_heuristic']:+.3f}" for lv in LEVERS]
        lines.append(f"| `{sc}` | {row['tiny']['vs_heuristic']:+.3f} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Where the gain over the heuristic comes from (means over the seeds; lakh rupees, ADR and "
        "RevPAR in rupees):",
        "",
        "| Scenario | Raw | Season profit | Terminal value | ADR: tiny, heuristic "
        "| RevPAR: tiny, heuristic |",
        "|---|---|---|---|---|---|",
    ]
    for sc in scenarios:
        ps = [(sc, s) for s in seeds]

        def mean(key: str, who: str, ps: list[Pair] = ps) -> float:
            if who == "tiny":
                return statistics.fmean(runs["tiny"][p][key] for p in ps)
            return statistics.fmean(base[p]["heuristic"][key] for p in ps)

        gain = {
            k: (mean(k, "tiny") - mean(k, "heuristic")) / 1e5 for k in ("raw", "profit", "terminal")
        }
        report["scenarios"][sc]["gain_lakh"] = gain
        lines.append(
            f"| `{sc}` | {gain['raw']:+.2f} | {gain['profit']:+.2f} | {gain['terminal']:+.2f} "
            f"| {mean('adr', 'tiny'):,.0f}, {mean('adr', 'heuristic'):,.0f} "
            f"| {mean('revpar', 'tiny'):,.0f}, {mean('revpar', 'heuristic'):,.0f} |"
        )
    lines += ["", "Weights:", "", "```", *describe(w), "```"]
    args.out.mkdir(parents=True, exist_ok=True)
    stem = "evaluation-heldout" if args.heldout else "evaluation"
    (args.out / f"{stem}.json").write_text(json.dumps(report, indent=1) + "\n")
    (args.out / f"{stem}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="evolution strategies on generated variants")
    tr.add_argument("--out", type=Path, default=REPO / "runs" / "tiny")
    tr.add_argument("--gens", type=int, default=50)
    tr.add_argument("--variants", type=int, default=32, help="training variants per template")
    tr.add_argument("--per-template", type=int, default=2, help="seasons per template a gen")
    tr.add_argument("--pairs", type=int, default=8, help="antithetic pairs a generation")
    tr.add_argument("--sigma", type=float, default=0.2)
    tr.add_argument("--lr", type=float, default=0.05)
    tr.add_argument("--decay", type=float, default=0.005, help="pull towards the heuristic")
    tr.add_argument("--dev-every", type=int, default=5)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--workers", type=int, default=8)
    ev = sub.add_parser("evaluate", help="the public scenarios on seeds 1000+")
    ev.add_argument("--weights", type=Path, help="a weights.json (default: TRAINED)")
    ev.add_argument("--out", type=Path, default=REPO / "runs" / "tiny")
    ev.add_argument("--first-seed", type=int, default=1000)
    ev.add_argument("--seeds", type=int, default=10)
    ev.add_argument("--workers", type=int, default=8)
    ev.add_argument(
        "--heldout", action="store_true", help="the held-out scenarios instead (scores only)"
    )
    args = ap.parse_args()
    train(args) if args.cmd == "train" else evaluate(args)


if __name__ == "__main__":
    main()
