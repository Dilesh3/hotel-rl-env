"""The market: demand indices, comp-set rates, the rack ladder, and what the hotel knows of
them (the known event index and its forecast error).

Everything here is a pure function of its arguments: no global RNG, no state. Noise comes
from keyed streams and is cached per all inputs that determine it.

Two indices (the weekday effect is applied exactly once):
- `event_index`: season x citywides x shocks. No weekday. `demand.shopper_count` multiplies the
  base by this and by each segment's own `dow`.
- `true_index` / `known_index`: event index x the weekday-weighted segment mix (`dow_mix`). This is
  the market-level demand the comp set prices on; it is used for comp rates only.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache

import numpy as np

from hotel_rl_env.config import SEGMENTS, ScenarioConfig, Shock
from hotel_rl_env.rng import stream

# J: sold-out comps rise linearly from the index at which none are full to the index at which
# all are.
_SOLD_OUT_LO = 1.0
_SOLD_OUT_HI = 1.5
# J: comp-set occupancy = base + slope * (true index - 1) + noise, clipped to [0, 1].
_OCC_BASE = 0.65
_OCC_SLOPE = 0.40
_OCC_NOISE_SD = 0.04


def _known(shock: Shock, day: int, who: str) -> bool:
    if who == "market":
        return day >= shock.market_day
    if who == "hotel":
        return shock.news_day is not None and day >= shock.news_day
    raise ValueError(f"who must be 'market' or 'hotel', got {who!r}")


def _base_index(cfg: ScenarioConfig, night: int) -> float:
    """Season x citywides. Overlapping season ranges multiply; an uncovered night is 1.0."""
    out = 1.0
    for a, b, mult in cfg.season:
        if a <= night <= b:
            out *= mult
    for c in cfg.citywides:
        if c.nights[0] <= night <= c.nights[1]:
            out *= c.mult
    return out


def _shock_index(cfg: ScenarioConfig, night: int, include: Callable[[Shock], bool]) -> float:
    out = 1.0
    for s in cfg.shocks:
        if s.nights[0] <= night <= s.nights[1] and include(s):
            out *= s.mult
    return out


def event_index(cfg: ScenarioConfig, night: int) -> float:
    """True season x citywides x shocks for a night (no weekday effect)."""
    return _base_index(cfg, night) * _shock_index(cfg, night, lambda s: True)


def known_event_index(cfg: ScenarioConfig, night: int, day: int, who: str) -> float:
    """`event_index` with each shock counted only once `who` ('market' or 'hotel') knows of it."""
    return _base_index(cfg, night) * _shock_index(cfg, night, lambda s: _known(s, day, who))


def dow_mix(cfg: ScenarioConfig, night: int) -> float:
    """Weekday effect of the market: segments' dow factors weighted by their base shoppers."""
    wd = cfg.weekday(night)
    total = sum(cfg.base_shoppers[s] for s in SEGMENTS)
    return sum(cfg.base_shoppers[s] * cfg.segment(s).dow[wd] for s in SEGMENTS) / total


def true_index(cfg: ScenarioConfig, night: int) -> float:
    """Market demand index for comp rates: event index x weekday mix (shocks always included)."""
    return event_index(cfg, night) * dow_mix(cfg, night)


def known_index(cfg: ScenarioConfig, night: int, day: int, who: str) -> float:
    """`true_index` with shocks included only when known to `who` on `day`."""
    return known_event_index(cfg, night, day, who) * dow_mix(cfg, night)


@lru_cache(maxsize=256)
def _ar1_noise(seed: int, horizon: int, sd: float, ar: float) -> tuple[float, ...]:
    """Mean-one lognormal multipliers from a stationary AR(1) series over nights."""
    z = stream(seed, "comp_noise").standard_normal(horizon)
    x = np.empty(horizon)
    x[0] = z[0]
    scale = math.sqrt(1.0 - ar * ar)
    for i in range(1, horizon):
        x[i] = ar * x[i - 1] + scale * z[i]
    return tuple(float(v) for v in np.exp(sd * x - 0.5 * sd * sd))


def comp_noise(cfg: ScenarioConfig, seed: int) -> tuple[float, ...]:
    p = cfg.params
    return _ar1_noise(seed, cfg.horizon_days, p.comp_noise_sd, p.comp_noise_ar)


def comp_rate(cfg: ScenarioConfig, seed: int, night: int, day: int) -> float:
    """The comp-set median rate for `night` as the market sees it on `day`."""
    idx = known_index(cfg, night, day, "market")
    return cfg.comp_base * idx**cfg.params.comp_demand_exponent * comp_noise(cfg, seed)[night]


def comps_sold_out(cfg: ScenarioConfig, night: int, day: int) -> int:
    """How many comps are sold out: monotone in the market-known index, 0..comp_count."""
    k = cfg.params.comp_count
    idx = known_index(cfg, night, day, "market")
    frac = (idx - _SOLD_OUT_LO) / (_SOLD_OUT_HI - _SOLD_OUT_LO)
    return round(k * min(1.0, max(0.0, frac)))


@lru_cache(maxsize=256)
def _occ_noise(seed: int, horizon: int) -> tuple[float, ...]:
    z = stream(seed, "comp_occupancy").standard_normal(horizon)
    return tuple(float(v) * _OCC_NOISE_SD for v in z)


def comp_occupancy(cfg: ScenarioConfig, seed: int, night: int) -> float:
    """Realised comp-set occupancy of a night (views report it a week behind)."""
    occ = _OCC_BASE + _OCC_SLOPE * (true_index(cfg, night) - 1.0)
    occ += _occ_noise(seed, cfg.horizon_days)[night]
    return min(1.0, max(0.0, occ))


def rack_ladder(cfg: ScenarioConfig, seed: int) -> list[float]:
    """The day-0 rack rate of every night: positioning x the day-0 comp rate, whole rupees."""
    return [
        float(round(cfg.positioning * comp_rate(cfg, seed, n, 0))) for n in range(cfg.horizon_days)
    ]


def nominal_rack(cfg: ScenarioConfig) -> list[float]:
    """Seed-free, noise-free rack ladder; the scenario constant behind V."""
    e = cfg.params.comp_demand_exponent
    return [
        cfg.positioning * cfg.comp_base * known_index(cfg, n, 0, "market") ** e
        for n in range(cfg.horizon_days)
    ]


def forecast_error(cfg: ScenarioConfig, seed: int, night: int, day: int) -> float:
    """Mean-one lognormal forecast-error multiplier; redrawn weekly. Pure (keyed stream)."""
    sd = cfg.params.forecast_error_sd
    z = float(stream(seed, "forecast", night, day // 7).standard_normal())
    return math.exp(sd * z - 0.5 * sd * sd)
