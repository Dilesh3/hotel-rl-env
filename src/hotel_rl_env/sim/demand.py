"""Demand: shopper pools, multinomial-logit choice, marketing.

Pure functions of their arguments. Shopper counts come from keyed streams
(seed, "shoppers", segment, night, request day), never from a sequential id, and one
Poisson draw is one uniform inverted through the CDF, so a paired run that changes a price or a
marketing level sees the same uniforms (common random numbers).
"""

from __future__ import annotations

import math
from functools import lru_cache

from hotel_rl_env.config import ScenarioConfig, SegmentParams, SimParams
from hotel_rl_env.rng import stream
from hotel_rl_env.sim.market import event_index

# Pre-season marketing days fed to the adstock so day 0 starts at the steady state of the starting
# budget (0.6 ** 30 ~ 2e-7: 30 days is the infinite history to float precision).
PRESEASON_SPEND_DAYS = 30

OPTIONS: tuple[str, ...] = ("standard", "premium", "outside")
_POISSON_LOG_SPACE = 700.0  # means from here up are inverted in log space (no exp underflow)


@lru_cache(maxsize=64)
def _lead_pmf(lead_mean: float, lead_max: int) -> tuple[float, ...]:
    def mean(q: float) -> float:
        w = [q**k for k in range(lead_max + 1)]
        return sum(k * x for k, x in enumerate(w)) / sum(w)

    # Truncation lowers the mean, so solve for the ratio q whose truncated mean is `lead_mean`
    # (mean(q) is increasing in q). A target above the uniform mean is clamped to q = 1.
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if mean(mid) < lead_mean else (lo, mid)
    w = [hi**k for k in range(lead_max + 1)]
    total = sum(w)
    return tuple(x / total for x in w)


def lead_pmf(seg: SegmentParams) -> list[float]:
    """P(lead = k days), k = 0..lead_max: truncated geometric whose mean is `lead_mean`."""
    return list(_lead_pmf(seg.lead_mean, seg.lead_max))


def los_from_uniform(seg: SegmentParams, u: float) -> int:
    """Length of stay (nights, >= 1) by inverting the geometric CDF at `u`; mean `los_mean`."""
    p = 1.0 / seg.los_mean
    if p >= 1.0:
        return 1
    return 1 + int(math.log(1.0 - u) / math.log(1.0 - p))


def marketing_scale(cfg: ScenarioConfig) -> float:
    """Rupees per day of steady spend at which the lift reaches 1 - 1/e of its maximum:
    `mkt_scale_frac` x the full-house rooms revenue at the comp base, so the curve scales with
    the hotel."""
    return cfg.params.mkt_scale_frac * cfg.total_rooms * cfg.comp_base * cfg.positioning


def marketing_mult(cfg: ScenarioConfig, spend_history: list[float], day: int) -> float:
    """Leisure demand multiplier on `day` from daily spend (index = day).

    The effect lags spend by `mkt_lag_days` and carries over geometrically with
    `mkt_adstock_decay`. The adstock is normalised by (1 - decay), so steady spend s per day gives
    adstock s, and steady spend of `marketing_scale(cfg)` gives 1 - 1/e of the maximum lift.
    Spend on day d has no effect before day d + lag.
    """
    p = cfg.params
    decay = p.mkt_adstock_decay
    last = min(day - p.mkt_lag_days, len(spend_history) - 1)
    adstock = 0.0
    for d in range(last, -1, -1):
        adstock += (1.0 - decay) * decay ** (day - p.mkt_lag_days - d) * spend_history[d]
    return 1.0 + p.mkt_max_lift * (1.0 - math.exp(-adstock / marketing_scale(cfg)))


def start_lift(cfg: ScenarioConfig) -> float:
    """The leisure multiplier of the starting marketing budget after the pre-season's spend: the
    warm-up runs at it, day 0 starts at it, and the hotel's forecast assumes it.
    A scenario constant."""
    days = PRESEASON_SPEND_DAYS
    return marketing_mult(cfg, [cfg.start_marketing] * days, days)


def _poisson_inverse(u: float, lam: float) -> int:
    """Poisson(lam) by inverting the CDF at one uniform; monotone in lam."""
    if lam <= 0.0:
        return 0
    if lam >= _POISSON_LOG_SPACE:  # exp(-lam) underflows near 745: sum the terms in log space
        log_lam, cdf, k = math.log(lam), 0.0, 0
        while True:
            cdf += math.exp(k * log_lam - lam - math.lgamma(k + 1))
            if u <= cdf or k > lam + 50.0 * math.sqrt(lam):
                return k
            k += 1
    p = math.exp(-lam)
    cdf = p
    k = 0
    while u > cdf and k < 10_000:
        k += 1
        p *= lam / k
        cdf += p
    return k


def shopper_mean(
    cfg: ScenarioConfig, segment: str, night: int, day: int, mkt_mult: float = 1.0
) -> float:
    """Expected shoppers for `night` arriving on `day`: base x event index x the
    segment's weekday factor x P(lead) x marketing (leisure only)."""
    seg = cfg.segment(segment)
    lead = night - day
    if lead < 0 or lead > seg.lead_max:
        return 0.0
    wd = cfg.weekday(night)
    mean = cfg.base_shoppers[segment] * event_index(cfg, night) * seg.dow[wd] * lead_pmf(seg)[lead]
    return mean * (mkt_mult if segment == "leisure" else 1.0)


def shopper_count(
    cfg: ScenarioConfig, seed: int, segment: str, night: int, day: int, mkt_mult: float
) -> int:
    """Poisson shopper count for (segment, night, day). Independent of prices."""
    lam = shopper_mean(cfg, segment, night, day, mkt_mult)
    u = float(stream(seed, "shoppers", segment, night, day).random())
    return _poisson_inverse(u, lam)


@lru_cache(maxsize=512)
def beta_for_elasticity(elasticity: float, share_at_market: float) -> float:
    """Price coefficient for a target elasticity at market price.

    `share_at_market` is the inside (booking) share P at market. With u_std = -b x and
    u_prem = pi - b (x + d) (x = BAR / comp), d log(P_std + P_prem) / dx = -b (1 - P) exactly, for
    any pi and d, so the elasticity is b (1 - P) and b = e / (1 - P).
    """
    return elasticity / (1.0 - share_at_market)


def _beta(cfg: ScenarioConfig, segment: str) -> float:
    return beta_for_elasticity(
        cfg.segment(segment).elasticity, 1.0 - cfg.params.outside_share_at_market
    )


def gst_rate(p: SimParams, tariff: float) -> float:
    """GST on one night's tariff: the low slab at or below the threshold."""
    return p.gst_low if tariff <= p.gst_threshold else p.gst_high


def guest_price(p: SimParams, tariff: float) -> float:
    """What a guest pays for one night at `tariff`, GST included."""
    return tariff * (1.0 + gst_rate(p, tariff))


def choice_probs(
    cfg: ScenarioConfig,
    segment: str,
    g_std: float,
    g_prem: float,
    comp: float,
    avail: set[str],
) -> dict[str, float]:
    """Multinomial-logit probabilities over "standard", "premium", "outside" (always available).

    `g_std` and `g_prem` are guest prices (GST included, see `stay_guest_price`); `comp` is the
    comp set's median tariff, before GST. Guests compare what they pay, so with g = guest_price:
    u_std = -b g_std/g(comp); u_prem = pi - b g_prem/g(comp); u_out = -b + c. The constant c is
    set so that, with everyone available at market (tariffs comp and comp + differential), the
    outside share equals `outside_share_at_market` S on every night, whichever GST slabs apply:
        e^{u_out} = S/(1-S) (e^{u_std} + e^{u_prem})  at market, so
        c = b + ln(S/(1-S) (e^{-b} + e^{pi - b g(comp + diff)/g(comp)})).
    With both prices in one slab the tax cancels out of every ratio. Options not in `avail` are
    dropped. Returns zeros for dropped options.
    """
    seg = cfg.segment(segment)
    p = cfg.params
    b = _beta(cfg, segment)
    s = p.outside_share_at_market
    pi = seg.premium_pref
    g_comp = guest_price(p, comp)
    m_prem = guest_price(p, comp + cfg.premium_differential) / g_comp
    c = b + math.log(s / (1.0 - s) * (math.exp(-b) + math.exp(pi - b * m_prem)))
    u = {
        "standard": -b * g_std / g_comp,
        "premium": pi - b * g_prem / g_comp,
        "outside": -b + c,
    }
    w = {k: math.exp(v) for k, v in u.items() if k == "outside" or k in avail}
    total = sum(w.values())
    return {k: w.get(k, 0.0) / total for k in OPTIONS}


def stay_guest_price(
    p: SimParams, bar: list[float], night: int, nights: int, room_type: str, differential: float
) -> float:
    """Mean nightly guest price over the stay: each night's tariff (BAR, plus the differential
    for premium) with its own GST slab (nights past the end of `bar` are ignored)."""
    extra = differential if room_type == "premium" else 0.0
    stay = bar[night : night + nights]
    return sum(guest_price(p, x + extra) for x in stay) / len(stay)
