"""Scoring: raw score, normalisation against the baselines, and the normalised
per-day reward for training."""

from __future__ import annotations

import copy
import functools
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from hotel_rl_env.config import SCENARIO_ERRORS, ScenarioConfig, config_hash, load_scenario
from hotel_rl_env.env import DEFAULT_TOOL_CAP, HotelEnv
from hotel_rl_env.episode import EpisodeResult
from hotel_rl_env.policies import DoNothingPolicy, HeuristicPolicy, OraclePolicy, run_policy

# The normalisation's absolute floor: small against a
# season's profit. It guards a tiny oracle gap and never binds on the public
# scenarios.
GAP_FLOOR = 50_000.0


def gap(raw_none: float, raw_oracle: float) -> float:
    """The normalisation's denominator: oracle - do-nothing, floored at 5 % of |do-nothing| and
    at GAP_FLOOR, so it is never zero or tiny."""
    return max(raw_oracle - raw_none, 0.05 * abs(raw_none), GAP_FLOOR)


def normalise(raw: float, raw_none: float, raw_oracle: float) -> tuple[float, float]:
    """(unclipped, clipped to [0, 1]): (raw - do-nothing) / `gap`."""
    value = (raw - raw_none) / gap(raw_none, raw_oracle)
    return value, min(1.0, max(0.0, value))


def normalise_over_seeds(
    raws: Sequence[float], nones: Sequence[float], oracles: Sequence[float]
) -> tuple[float, float]:
    """(normalised score, its SE) of an agent over several seeds of one scenario.

    The ratio of the mean gains, mean(raw - none) / mean(oracle - none), with the delta-method
    standard error and `normalise`'s floors on the mean gap. Unlike the mean of per-seed ratios,
    it is not thrown about by a seed whose oracle - none gap happens to be small.
    """
    n = len(raws)
    if n < 2 or len(nones) != n or len(oracles) != n:
        raise ValueError("need at least two seeds and equal-length sequences")
    gains = [r - z for r, z in zip(raws, nones, strict=True)]
    gaps = [o - z for o, z in zip(oracles, nones, strict=True)]
    # the same floors as `normalise`, on the means
    mean_gap = max(statistics.fmean(gaps), 0.05 * abs(statistics.fmean(nones)), GAP_FLOOR)
    ratio = statistics.fmean(gains) / mean_gap
    if mean_gap > statistics.fmean(gaps):  # a floor binds: the denominator is a constant
        gaps = [mean_gap] * n
    resid = [g - ratio * d for g, d in zip(gains, gaps, strict=True)]
    return ratio, statistics.stdev(resid) / math.sqrt(n) / abs(mean_gap)


def scenario_hash(scenario: str) -> str:
    """`config_hash` of a scenario name or YAML path as it loads now, so an edited YAML never
    hits another config's cache."""
    return config_hash(load_scenario(scenario))


def source_matches(source: str, cfg: ScenarioConfig) -> bool:
    """Whether scenario `source` (a name or YAML path) loads as exactly `cfg`; False when it does
    not load. Baselines run from the source, so they are a config's reference only then."""
    try:
        return scenario_hash(source) == config_hash(cfg)
    except SCENARIO_ERRORS:
        return False


@functools.lru_cache(maxsize=128)
def _baselines_cached(
    scenario: str, seed: int, cfg_hash: str, cap: int
) -> dict[str, EpisodeResult]:
    # cfg_hash is only a cache key: a YAML edited mid-process misses the cache instead of
    # returning the old config's baselines.
    return {
        p.name: run_policy(p, scenario, seed, max_tool_calls_per_day=cap)
        for p in (DoNothingPolicy(), HeuristicPolicy(), OraclePolicy())
    }


def baseline_results(
    scenario: str,
    seed: int,
    max_tool_calls_per_day: int = DEFAULT_TOOL_CAP,
) -> dict[str, EpisodeResult]:
    """do_nothing / heuristic / oracle results for a scenario name or YAML path, run under the
    same per-day tool-call cap as the episode they score (the heuristic plans cap - 1 actions).

    Deterministic, so cached per process, keyed by (source, seed, config hash, cap).
    """
    key = scenario_hash(scenario)
    cached = _baselines_cached(scenario, seed, key, max_tool_calls_per_day)
    return copy.deepcopy(cached)


def score_episode(
    result: EpisodeResult,
    scenario: str,
    seed: int,
    max_tool_calls_per_day: int = DEFAULT_TOOL_CAP,
) -> dict:
    """Normalise `result` against the baselines of `scenario` (a name or a YAML path)."""
    b = baseline_results(scenario, seed, max_tool_calls_per_day)
    unclipped, clipped = normalise(result.raw, b["do_nothing"].raw, b["oracle"].raw)
    return {
        "raw": result.raw,
        "normalised": unclipped,
        "normalised_clipped": clipped,
        "baselines": {k: v.raw for k, v in b.items()},
    }


def check_config(meta: dict) -> str:
    """The scenario source a recorded episode is scored from (`scenario_source`, else
    `scenario`), after checking it still loads as the config the episode ran on (when the meta
    records `config_hash`). ValueError otherwise: its baselines would be another config's."""
    source = meta.get("scenario_source") or meta["scenario"]
    recorded = meta.get("config_hash")
    if recorded is None:
        return source
    try:
        now = scenario_hash(source)
    except SCENARIO_ERRORS as e:
        raise ValueError(f"the episode's scenario {source!r} no longer loads: {e}") from None
    if now != recorded:
        raise ValueError(
            f"the episode ran on config {recorded}, but {source!r} now loads as {now} (an edited "
            "YAML?); its baselines would be another config's"
        )
    return source


def score_record(meta: dict, end: dict) -> dict:
    """`score_episode` for a recorded episode (trajectory `meta` and `episode_end` records),
    under the scenario source, seed and tool cap it ran with (`check_config` first)."""
    return score_episode(
        EpisodeResult.from_record(meta, end),
        check_config(meta),
        meta["seed"],
        max_tool_calls_per_day=meta.get("max_tool_calls_per_day") or DEFAULT_TOOL_CAP,
    )


# --------------------------------------------------------------------------- training reward


@dataclass(frozen=True)
class RewardReference:
    """The reference for a normalised per-day reward on one (scenario, seed): day d's reward is
    (the agent's reward that day - do-nothing's) / `scale`. Over a season these sum to the
    unclipped normalised score exactly: do-nothing earns 0 and the oracle about 1. Do-nothing on
    the same seed sees the same shoppers (common random numbers), so subtracting its day removes
    the weekday, season and shock swings that dominate a raw daily profit."""

    do_nothing_days: tuple[float, ...]
    scale: float

    def normalise_day(self, day: int, reward: float) -> float:
        return (reward - self.do_nothing_days[day]) / self.scale


@functools.lru_cache(maxsize=256)
def _do_nothing_days(scenario: str, seed: int, cfg_hash: str) -> tuple[float, ...]:
    # cfg_hash is only a cache key, as in _baselines_cached
    env = HotelEnv(scenario)
    obs, _ = env.reset(seed)
    policy, days, done = DoNothingPolicy(), [], False
    while not done:
        day = env.sim.state.day
        obs, reward, done, _, _ = env.step(policy.act(obs, env))
        if done or env.sim.state.day != day:
            days.append(reward)
    return tuple(days)


def reward_reference(
    scenario: str, seed: int, max_tool_calls_per_day: int = DEFAULT_TOOL_CAP
) -> RewardReference:
    """The normalised reward's reference for a scenario name or YAML path (cached per process,
    keyed by its config hash like `baseline_results`)."""
    b = baseline_results(scenario, seed, max_tool_calls_per_day)
    days = _do_nothing_days(scenario, seed, scenario_hash(scenario))
    return RewardReference(days, gap(b["do_nothing"].raw, b["oracle"].raw))
