"""Behaviour fingerprint of the environment.

`uv run python scripts/golden.py > tests/fixtures/golden.txt` prints one SHA-256 per (policy, public
scenario, seed) over the full trajectory records (the `version` field removed), for every
policy in `policies/` and seeds 0 and 1000, plus hashes of the tool schemas, the hotel facts,
the day-0 briefing and the day-0 messages of each scenario. A refactor that changes no behaviour
leaves the file identical: `diff <(uv run python scripts/golden.py) tests/fixtures/golden.txt`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable

from hotel_rl_env.chat.context import build_day_messages
from hotel_rl_env.config import list_scenarios
from hotel_rl_env.env import HotelEnv
from hotel_rl_env.policies import (
    AcceptAllGroups,
    AlwaysMaxPrice,
    AlwaysMinPrice,
    DoNothingPolicy,
    EndNeglectStaff,
    EndPumpMinPrice,
    HeuristicPolicy,
    MaxMarketing,
    MaxOverbook,
    OraclePolicy,
    Policy,
    RunDown,
    SlashHeadcountDay0,
    run_policy,
)
from hotel_rl_env.trajectory import TrajectoryWriter

SEEDS = (0, 1000)


def _policies() -> list[Callable[[], Policy]]:
    """Fresh-policy factories (a policy keeps per-season state)."""
    return [
        DoNothingPolicy,
        HeuristicPolicy,
        OraclePolicy,
        AlwaysMaxPrice,
        AlwaysMinPrice,
        MaxOverbook,
        MaxMarketing,
        EndPumpMinPrice,
        EndNeglectStaff,
        lambda: SlashHeadcountDay0(0.5),
        lambda: SlashHeadcountDay0(0.5, ("housekeeping",)),
        RunDown,
        AcceptAllGroups,
    ]


def _sha(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def main() -> None:
    for name in list_scenarios():
        env = HotelEnv(name)
        obs, _ = env.reset(0)
        print(f"{name} tool_schemas {_sha(env.tool_schemas())}")
        print(f"{name} hotel_facts {_sha(env.hotel_facts_text())}")
        print(f"{name} day0_briefing {_sha(obs.text)}")
        print(f"{name} day0_messages {_sha(build_day_messages(env, [], ''))}")
        for make in _policies():
            for seed in SEEDS:
                pol = make()
                w = TrajectoryWriter(None)
                run_policy(pol, name, seed, writer=w)
                recs = [{k: v for k, v in r.items() if k != "version"} for r in w.records]
                print(f"{name} {pol.name} s{seed} {_sha(recs)}")


if __name__ == "__main__":
    main()
