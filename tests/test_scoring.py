"""Scoring: normalisation against baselines."""

from __future__ import annotations

import pathlib

import pytest

from hotel_rl_env.env import HotelEnv
from hotel_rl_env.episode import EpisodeResult
from hotel_rl_env.policies import HeuristicPolicy
from hotel_rl_env.scoring import (
    GAP_FLOOR,
    baseline_results,
    normalise,
    normalise_over_seeds,
    reward_reference,
    score_episode,
)


def test_normalise_endpoints() -> None:
    assert normalise(500_000.0, 500_000.0, 1_500_000.0) == (0.0, 0.0)
    assert normalise(1_500_000.0, 500_000.0, 1_500_000.0) == (1.0, 1.0)


def test_normalise_above_oracle_and_below_none() -> None:
    unclipped, clipped = normalise(2_000_000.0, 500_000.0, 1_500_000.0)
    assert unclipped == pytest.approx(1.5)
    assert clipped == 1.0
    unclipped, clipped = normalise(0.0, 500_000.0, 1_500_000.0)
    assert unclipped == pytest.approx(-0.5)
    assert clipped == 0.0


def test_normalise_floor_denominator() -> None:
    assert GAP_FLOOR == 50_000.0  # rupees
    # oracle <= none: denominator = max(neg, 0.05 * 5,000,000, 50,000) = 250,000
    unclipped, _ = normalise(5_250_000.0, 5_000_000.0, 4_500_000.0)
    assert unclipped == pytest.approx(1.0)
    # tiny |none|: the 50,000 floor applies
    unclipped, _ = normalise(25_000.0, 0.0, 5_000.0)
    assert unclipped == pytest.approx(0.5)


def test_score_episode_uses_cached_baselines() -> None:
    b = baseline_results("goa_boutique_offseason", 0)
    assert set(b) == {"do_nothing", "heuristic", "oracle"}
    assert baseline_results("goa_boutique_offseason", 0)["heuristic"].raw == b["heuristic"].raw
    res = EpisodeResult(
        policy="x",
        scenario="goa_boutique_offseason",
        seed=0,
        raw=b["do_nothing"].raw,
        profit=0.0,
        terminal_value=0.0,
        diagnostics={},
    )
    s = score_episode(res, "goa_boutique_offseason", 0)
    assert s["raw"] == b["do_nothing"].raw
    assert s["normalised"] == pytest.approx(0.0)
    assert s["normalised_clipped"] == pytest.approx(0.0)
    assert s["baselines"] == {k: v.raw for k, v in b.items()}


def test_baseline_results_are_not_aliased() -> None:
    b = baseline_results("goa_boutique_offseason", 0)
    b["heuristic"].diagnostics["walked"] = -999
    b.pop("oracle")
    again = baseline_results("goa_boutique_offseason", 0)
    assert "oracle" in again
    assert again["heuristic"].diagnostics["walked"] != -999


def test_normalise_over_seeds_is_the_ratio_of_mean_gains() -> None:
    # gains 250k and 500k over gaps 500k and 2M: per-seed ratios 0.5 and 0.25;
    # the ratio of means is 375k / 1.25M
    mean, se = normalise_over_seeds([750e3, 1e6], [500e3, 500e3], [1e6, 2.5e6])
    assert mean == pytest.approx(0.3)
    # delta method: residuals gain - 0.3 x gap = +-100k, sd sqrt(2) x 100k,
    # se = sd / sqrt(2) / 1.25M
    assert se == pytest.approx(2**0.5 * 1e5 / 2**0.5 / 1.25e6)


def test_normalise_over_seeds_needs_two_seeds() -> None:
    with pytest.raises(ValueError):
        normalise_over_seeds([1.0], [0.0], [2.0])


def test_normalise_over_seeds_floors_the_gap_like_normalise() -> None:
    # mean gap 5,000 is below the floor max(0.05 x 2,500,000, 50,000) = 125,000
    mean, _ = normalise_over_seeds(
        [2_525_000.0, 2_525_000.0], [2_500_000.0, 2_500_000.0], [2_502_500.0, 2_507_500.0]
    )
    assert mean == pytest.approx(25_000.0 / 125_000.0)


def _day_rewards(policy: object, scenario: str, seed: int) -> list[float]:
    """The policy's reward on each day (the step that closed it)."""
    env = HotelEnv(scenario)
    obs, _ = env.reset(seed)
    out, done = [], False
    while not done:
        day = env.sim.state.day
        obs, r, done, _, _ = env.step(policy.act(obs, env))  # type: ignore[attr-defined]
        if env.sim.state.day != day or done:
            out.append(r)
    return out


def test_reward_reference_sums_to_the_normalised_score() -> None:
    scen, seed = "goa_boutique_offseason", 3
    ref = reward_reference(scen, seed)
    b = baseline_results(scen, seed)
    days = _day_rewards(HeuristicPolicy(), scen, seed)
    assert len(days) == len(ref.do_nothing_days)
    total = sum(ref.normalise_day(d, r) for d, r in enumerate(days))
    want = normalise(sum(days), b["do_nothing"].raw, b["oracle"].raw)[0]
    assert total == pytest.approx(want, abs=1e-9)
    assert sum(ref.do_nothing_days) == pytest.approx(b["do_nothing"].raw)
    dn = sum(ref.normalise_day(d, r) for d, r in enumerate(ref.do_nothing_days))
    assert dn == pytest.approx(0.0, abs=1e-12)


def test_score_record_refuses_another_config() -> None:
    """A recorded episode is scored only against the config it ran on: an edited YAML (or a
    different scenario under the same name) would give it the wrong baselines."""
    from hotel_rl_env.scoring import score_record

    meta = {"scenario": "goa_boutique_offseason", "seed": 0, "config_hash": "0" * 16}
    end = {"raw": 1.0, "profit": 1.0, "terminal_value": 0.0}
    with pytest.raises(ValueError, match="config"):
        score_record(meta, end)


def test_check_config_reports_a_scenario_that_does_not_load(tmp_path: pathlib.Path) -> None:
    """An edited YAML that no longer validates is a ValueError naming the problem, not a crash."""
    from hotel_rl_env.scoring import check_config

    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nhorizon_days: -3\n")
    with pytest.raises(ValueError, match="does not load"):
        check_config({"scenario": str(bad), "config_hash": "0" * 16})


def test_floored_gap_se_is_consistent() -> None:
    """When the floor binds, the denominator is a constant, so only the gains vary: constant gains
    have SE 0, and otherwise the SE is the gains' own over the floor."""
    import math
    import statistics

    nones, oracles = [2_500_000.0] * 2, [2_502_500.0, 2_507_500.0]  # floor 125,000 binds
    _, se = normalise_over_seeds([2_525_000.0] * 2, nones, oracles)
    assert se == pytest.approx(0.0, abs=1e-12)
    _, se = normalise_over_seeds([2_520_000.0, 2_530_000.0], nones, oracles)
    want = statistics.stdev([20_000.0, 30_000.0]) / math.sqrt(2) / 125_000.0
    assert se == pytest.approx(want)
