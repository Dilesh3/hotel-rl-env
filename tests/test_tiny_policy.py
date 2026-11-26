"""The tiny learned policy (`scripts/tiny_policy.py`): the frozen heuristic plus a few learned
numbers. With every weight at zero it is the heuristic, it reads public information only, and no
weights within the trained range make it send an invalid call."""

from __future__ import annotations

import numpy as np
import pytest
import tiny_policy
from tiny_policy import N_WEIGHTS, TRAINED, TinyPolicy

from hotel_rl_env.env import HotelEnv
from hotel_rl_env.policies import HeuristicPolicy
from hotel_rl_env.sim.engine import Simulation


def _season(policy: object, scenario: str, seed: int) -> tuple[float, list[dict], int]:
    """(raw score, every action, invalid actions) of one season."""
    env = HotelEnv(scenario)
    obs, _ = env.reset(seed)
    actions, invalid, done, total = [], 0, False, 0.0
    while not done:
        a = policy.act(obs, env)  # type: ignore[attr-defined]
        actions.append(a)
        obs, reward, done, _, info = env.step(a)
        total += reward
        invalid += bool(info["invalid_action"])
    return total, actions, invalid


@pytest.mark.parametrize("scenario", ["goa_boutique_offseason", "nagpur_aging_property"])
def test_zero_weights_are_the_heuristic(scenario: str) -> None:
    raw_h, acts_h, _ = _season(HeuristicPolicy(), scenario, 0)
    raw_t, acts_t, _ = _season(TinyPolicy(np.zeros(N_WEIGHTS)), scenario, 0)
    assert acts_t == acts_h
    assert raw_t == raw_h


def test_trained_weights_have_the_right_shape() -> None:
    assert len(TRAINED) == N_WEIGHTS
    with pytest.raises(ValueError):
        TinyPolicy([0.0] * (N_WEIGHTS + 1))


def test_reads_public_information_only(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise AssertionError("the tiny policy read oracle_view")

    monkeypatch.setattr(Simulation, "oracle_view", refuse)
    _season(TinyPolicy(TRAINED), "goa_boutique_offseason", 1)


@pytest.mark.parametrize("seed", [0, 1])
def test_random_weights_never_send_an_invalid_call(seed: int) -> None:
    # extreme weights: every adjustment pushed to its clip, both ways
    w = np.random.default_rng(seed).normal(0.0, 3.0, N_WEIGHTS)
    for scenario in ("delhi_city_conference", "udaipur_resort_peak"):
        _, _, invalid = _season(TinyPolicy(w), scenario, seed)
        assert invalid == 0


def test_groups_cover_every_weight() -> None:
    covered = sorted(i for s in tiny_policy.SLICES.values() for i in range(s.start, s.stop))
    assert covered == list(range(N_WEIGHTS))
