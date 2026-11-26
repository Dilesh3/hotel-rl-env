"""Walk breakdown for the benchmark seasons and the baselines (no API calls; local replays).

`uv run python scripts/bench/walks.py [--runs runs/v3]` prints, per season, the guests walked and
how many of them were premium guests walked while standard rooms stood empty (premium overflow is
never downgraded, and the overbooking limit applies to each room type as well as hotel-wide).
The heuristic and the oracle are replayed on the same seasons. Only the replayed season's own
nights are counted: `HotelEnv.reset` also simulates a hidden "last year" season for the briefing.
Writes `<runs>/walks.json`.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from hotel_rl_env.chat.chat_env import HotelChatEnv
from hotel_rl_env.env import HotelEnv
from hotel_rl_env.play import _load, unpack_action
from hotel_rl_env.policies.heuristic import HeuristicPolicy
from hotel_rl_env.policies.oracle import OraclePolicy
from hotel_rl_env.sim import reservations

ROOT = Path(__file__).resolve().parents[2] / "runs" / "v3"
LOG: list[dict[str, int]] = []
TARGET: list[Any] = [None]  # the state of the season being replayed
_orig = reservations.seat_night


def _spy(state: Any, cfg: Any, seed: int, night: int) -> dict[str, Any]:
    guests = [b for b in state.bookings if reservations.occupying(b, night) and not b.no_show]
    n = {t: sum(1 for b in guests if b.room_type == t) for t in cfg.rooms}
    cap = {t: reservations.sellable(state, t) for t in cfg.rooms}
    out = _orig(state, cfg, seed, night)
    if state is not TARGET[0]:  # e.g. the briefing's simulated last season
        return out
    walked = [b for b in state.bookings if b.id in set(out["walked_ids"])]
    prem = sum(1 for b in walked if b.room_type == "premium")
    std_free = max(0, cap["standard"] - n["standard"])
    LOG.append(
        {
            "walked": out["walked"],
            "premium_walked": prem,
            "premium_with_free_std": prem if std_free > 0 else 0,
        }
    )
    return out


def summary(tag: str) -> dict[str, Any]:
    w = sum(x["walked"] for x in LOG)
    p = sum(x["premium_walked"] for x in LOG)
    pf = sum(x["premium_with_free_std"] for x in LOG)
    LOG.clear()
    return {
        "season": tag,
        "walked": w,
        "premium_walked": p,
        "premium_walked_with_free_standard": pf,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT)
    root = ap.parse_args().runs
    reservations.seat_night = _spy  # the engine calls reservations.seat_night: count every walk
    rows = []
    for d in sorted(p for p in root.glob("*-*-s*") if (p / "score.json").exists()):
        meta, acts = _load(d)
        chat = HotelChatEnv(meta["scenario"])
        chat.reset(meta["seed"])
        TARGET[0] = chat.env.sim.state
        for a in acts:
            chat.call(*unpack_action(a))
            TARGET[0] = chat.env.sim.state
        rows.append(summary(d.name))
    pairs = sorted({(json.loads((d / "meta.json").read_text())["scenario"],
                     json.loads((d / "meta.json").read_text())["seed"])
                    for d in root.glob("*-*-s*") if (d / "score.json").exists()})  # fmt: skip
    for sc, seed in pairs:
        for name, cls in (("heuristic", HeuristicPolicy), ("oracle", OraclePolicy)):
            policy, env = cls(), HotelEnv(sc)
            obs, _ = env.reset(seed)
            TARGET[0] = env.sim.state
            done = False
            while not done:
                obs, _, done, _, _ = env.step(policy.act(obs, env))
            rows.append(summary(f"{name}-{sc}-s{seed}"))
    (root / "walks.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(
            f"{r['season']:42s} walked {r['walked']:3d}  premium {r['premium_walked']:3d}  "
            f"premium with standard free {r['premium_walked_with_free_standard']:3d}"
        )


if __name__ == "__main__":
    main()
