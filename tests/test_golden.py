"""The behaviour fingerprint (`tests/fixtures/golden.txt`, `scripts/golden.py`) still holds for one
policy x scenario x seed, so a behaviour change cannot land without regenerating the file."""

from __future__ import annotations

from pathlib import Path

import golden

from hotel_rl_env.policies import HeuristicPolicy, run_policy
from hotel_rl_env.trajectory import TrajectoryWriter

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "golden.txt"


def test_heuristic_goa_seed0_matches_the_fingerprint() -> None:  # 0.6 s: in the fast suite
    want = dict(line.rsplit(" ", 1) for line in GOLDEN.read_text().splitlines())
    pol = HeuristicPolicy()
    w = TrajectoryWriter(None)
    run_policy(pol, "goa_boutique_offseason", 0, writer=w)
    recs = [{k: v for k, v in r.items() if k != "version"} for r in w.records]
    assert golden._sha(recs) == want[f"goa_boutique_offseason {pol.name} s0"]
