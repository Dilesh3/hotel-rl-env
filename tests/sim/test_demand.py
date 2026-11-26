import math

import pytest

from hotel_rl_env.config import SimParams, load_scenario
from hotel_rl_env.sim import demand as dm
from hotel_rl_env.sim.market import event_index

SEGS = SimParams().segments


def _cfg(name="delhi_city_conference"):
    return load_scenario(name)


def _hotel_inside(cfg, seg, x):
    """Inside share with BAR = x * comp (premium BAR + differential), at guest prices."""
    comp, gp = cfg.comp_base, (lambda t: dm.guest_price(cfg.params, t))
    p = dm.choice_probs(
        cfg, seg, gp(x * comp), gp(x * comp + cfg.premium_differential), comp, ALL_TYPES
    )
    return p["standard"] + p["premium"]


ALL_TYPES = {"standard", "premium"}


def _elasticity(cfg, seg):
    h = 1e-5
    lo, hi = _hotel_inside(cfg, seg, 1 - h), _hotel_inside(cfg, seg, 1 + h)
    return -(math.log(hi) - math.log(lo)) / (math.log(1 + h) - math.log(1 - h))


def test_lead_pmf_mean_and_support():
    for name, target in (("leisure", 17), ("corporate", 5)):
        pmf = dm.lead_pmf(SEGS[name])
        assert sum(pmf) == pytest.approx(1.0)
        assert len(pmf) == SEGS[name].lead_max + 1
        assert sum(i * p for i, p in enumerate(pmf)) == pytest.approx(target, rel=0.01)
    assert dm.lead_pmf(SEGS["leisure"])[0] > 0


def test_los_geometric_mean():
    seg = SEGS["leisure"]
    n = 20000
    mean = sum(dm.los_from_uniform(seg, (i + 0.5) / n) for i in range(n)) / n
    assert mean == pytest.approx(seg.los_mean, rel=0.03)
    assert dm.los_from_uniform(seg, 0.0) == 1


def test_elasticity_at_market_matches_target_hotel_level():
    """Both rooms in one GST slab at market: the elasticity is exactly the target."""
    for name in ("leisure", "corporate"):
        for scen in ("goa_boutique_offseason", "nagpur_aging_property"):
            cfg = _cfg(scen)
            assert _elasticity(cfg, name) == pytest.approx(cfg.segment(name).elasticity, rel=0.01)


def test_a_premium_room_in_the_higher_slab_raises_the_elasticity_by_at_most_the_tax_ratio():
    """delhi's premium room (BAR 8,000) pays 18 %: a uniform BAR change moves its guest price by
    1.18 / 1.05 of the standard room's, so the hotel's elasticity rises, but no further."""
    cfg = _cfg("delhi_city_conference")
    p = cfg.params
    ratio = (1 + p.gst_high) / (1 + p.gst_low)
    for name in ("leisure", "corporate"):
        target = cfg.segment(name).elasticity
        assert target < _elasticity(cfg, name) < target * ratio


def test_outside_share_at_market():
    cfg = _cfg()
    for seg in ("leisure", "corporate"):
        assert 1 - _hotel_inside(cfg, seg, 1.0) == pytest.approx(cfg.params.outside_share_at_market)


def test_choice_saturates_and_outside_falls():
    cfg = _cfg()
    prev = 1.0
    for x in (1.2, 1.0, 0.8, 0.5, 0.2, 0.05):
        comp = cfg.comp_base
        p = dm.choice_probs(
            cfg,
            "leisure",
            x * comp,
            x * comp + cfg.premium_differential,
            comp,
            {"standard", "premium"},
        )
        assert sum(p.values()) == pytest.approx(1.0)
        assert p["outside"] < prev
        prev = p["outside"]
    assert prev > 0.0


def test_unavailable_options_dropped():
    cfg = _cfg()
    comp = cfg.comp_base
    p = dm.choice_probs(cfg, "corporate", comp, comp + 40, comp, {"standard"})
    assert p["premium"] == 0.0 and p["standard"] > 0 and sum(p.values()) == pytest.approx(1.0)
    p = dm.choice_probs(cfg, "corporate", comp, comp + 40, comp, set())
    assert p["outside"] == 1.0


def test_beta_cache_keyed_on_numbers():
    assert dm.beta_for_elasticity(1.5, 0.5) == pytest.approx(3.0)
    assert dm.beta_for_elasticity(1.5, 0.6) != dm.beta_for_elasticity(1.5, 0.5)


def test_marketing_mult_lag_and_diminishing():
    cfg = _cfg()
    lag = cfg.params.mkt_lag_days
    hist = [0.0] * 5 + [300.0]
    for d in range(5, 5 + lag):
        assert dm.marketing_mult(cfg, hist, d) == 1.0
    assert dm.marketing_mult(cfg, hist, 5 + lag) > 1.0
    assert dm.marketing_mult(cfg, [0.0] * 30, 20) == 1.0
    one = dm.marketing_mult(cfg, [150.0] * 40, 39) - 1
    two = dm.marketing_mult(cfg, [300.0] * 40, 39) - 1
    assert 0 < one < two < 2 * one
    scale = dm.marketing_scale(cfg)
    assert scale == pytest.approx(
        cfg.params.mkt_scale_frac * cfg.total_rooms * cfg.comp_base * cfg.positioning
    )
    steady = dm.marketing_mult(cfg, [scale] * 200, 199) - 1
    assert steady == pytest.approx(cfg.params.mkt_max_lift * (1 - math.exp(-1)), rel=1e-3)
    assert dm.marketing_mult(cfg, hist, 5 + lag + 40) < dm.marketing_mult(cfg, hist, 5 + lag)


def test_shopper_count_deterministic_and_price_free():
    cfg = _cfg()
    a = [dm.shopper_count(cfg, 3, "leisure", 20, d, 1.0) for d in range(0, 20)]
    b = [dm.shopper_count(cfg, 3, "leisure", 20, d, 1.0) for d in range(0, 20)]
    assert a == b
    assert [dm.shopper_count(cfg, 4, "leisure", 20, d, 1.0) for d in range(20)] != a
    # monotone in the mean (common random numbers)
    hi = [dm.shopper_count(cfg, 3, "leisure", 20, d, 1.2) for d in range(20)]
    assert all(h >= x for h, x in zip(hi, a, strict=True))
    assert dm.shopper_count(cfg, 3, "leisure", 20, 25, 1.0) == 0  # past the night


def test_shopper_mean_uses_event_index_and_own_dow():
    cfg = _cfg()
    seg = cfg.segment("corporate")
    night, day = 10, 4
    want = (
        cfg.base_shoppers["corporate"]
        * event_index(cfg, night)
        * seg.dow[(cfg.start_weekday + night) % 7]
        * dm.lead_pmf(seg)[night - day]
    )
    assert dm.shopper_mean(cfg, "corporate", night, day) == pytest.approx(want)
    # marketing is leisure only
    assert dm.shopper_mean(cfg, "corporate", night, day, 2.0) == pytest.approx(want)


def test_shopper_pool_poisson_mean():
    cfg = _cfg()
    n, day = 10, 0
    lam = dm.shopper_mean(cfg, "leisure", 10, 0)
    tot = sum(dm.shopper_count(cfg, s, "leisure", n, day, 1.0) for s in range(400)) / 400
    assert tot == pytest.approx(lam, abs=4 * math.sqrt(lam / 400) + 0.05)


def test_stay_price():
    p, bar = SimParams(gst_low=0.0, gst_high=0.0), [100.0, 110.0, 120.0, 130.0]  # GST off
    assert dm.stay_guest_price(p, bar, 1, 2, "standard", 40.0) == 115.0
    assert dm.stay_guest_price(p, bar, 1, 2, "premium", 40.0) == 155.0
    assert dm.stay_guest_price(p, bar, 3, 3, "standard", 40.0) == 130.0


@pytest.mark.parametrize("lam", [700.0, 800.0, 5_000.0])
def test_poisson_inverse_survives_large_means(lam: float) -> None:
    """exp(-lam) underflows to 0 above ~745; the inversion must still land near lam (it used to
    return its 10,000 cap) and stay monotone in u and lam (common random numbers)."""
    from hotel_rl_env.sim.demand import _poisson_inverse

    lo, mid, hi = (_poisson_inverse(u, lam) for u in (0.05, 0.5, 0.95))
    assert lo <= mid <= hi
    assert abs(mid - lam) <= 1 + 0.01 * lam
    assert lam - 3 * lam**0.5 <= lo and hi <= lam + 3 * lam**0.5
    assert _poisson_inverse(0.5, lam * 1.01) >= mid


# ---------------------------------------------------------------- GST

ALL = {"standard", "premium"}


def _gst_cfg(diff: float = 1800.0, low: float = 0.05, high: float = 0.18):
    cfg = _cfg()
    params = cfg.params.model_copy(update={"gst_low": low, "gst_high": high})
    return cfg.model_copy(update={"params": params, "premium_differential": diff})


def test_gst_slab_boundary() -> None:
    p = _gst_cfg().params
    assert dm.gst_rate(p, 7500.0) == 0.05
    assert dm.gst_rate(p, 7500.01) == 0.18
    assert dm.guest_price(p, 8000) == pytest.approx(9440)
    assert dm.guest_price(p, 7500) == pytest.approx(7875)


def test_straddling_stay_pays_each_nights_slab() -> None:
    p = _gst_cfg().params
    std = dm.stay_guest_price(p, [7000, 8000], 0, 2, "standard", 1800)
    assert std == pytest.approx((7350 + 9440) / 2)
    prem = dm.stay_guest_price(p, [5000, 6000], 0, 2, "premium", 1800)
    assert prem == pytest.approx((6800 * 1.05 + 7800 * 1.18) / 2)


def test_gst_cancels_when_both_below_threshold() -> None:
    cfg_gst, cfg_flat = _gst_cfg(diff=1500), _gst_cfg(diff=1500, low=0.0, high=0.0)
    gp = lambda x: dm.guest_price(cfg_gst.params, x)  # noqa: E731
    taxed = dm.choice_probs(cfg_gst, "leisure", gp(5200), gp(6700), 5000, ALL)
    flat = dm.choice_probs(cfg_flat, "leisure", 5200, 6700, 5000, ALL)
    assert taxed == pytest.approx(flat)


def test_outside_share_at_market_holds_across_the_threshold() -> None:
    cfg = _gst_cfg()  # comp 7000 is in the 5 % slab, its premium 8800 in the 18 % slab
    gp = lambda x: dm.guest_price(cfg.params, x)  # noqa: E731
    for seg in ("leisure", "corporate"):
        pr = dm.choice_probs(cfg, seg, gp(7000), gp(8800), 7000, ALL)
        assert pr["outside"] == pytest.approx(cfg.params.outside_share_at_market)


def test_threshold_kink() -> None:
    cfg = _gst_cfg()
    gp = lambda x: dm.guest_price(cfg.params, x)  # noqa: E731

    def booked(bar: float) -> float:
        return 1 - dm.choice_probs(cfg, "leisure", gp(bar), gp(bar + 1800), 7000, ALL)["outside"]

    assert booked(7500) - booked(7600) > 3 * (booked(7400) - booked(7500))


def test_gst_defaults_are_the_hotel_slabs() -> None:
    """5 % at or below ₹7,500 a night, 18 % above."""
    p = SimParams()
    assert (p.gst_threshold, p.gst_low, p.gst_high) == (7500.0, 0.05, 0.18)
    assert dm.guest_price(p, 7500.0) == pytest.approx(7875.0)
    assert dm.guest_price(p, 9000.0) == pytest.approx(10620.0)


def test_gst_off_is_inert() -> None:
    p = SimParams(gst_low=0.0, gst_high=0.0)
    assert dm.guest_price(p, 9000.0) == 9000.0
    assert dm.stay_guest_price(p, [100.0, 120.0], 0, 2, "premium", 40.0) == 150.0
