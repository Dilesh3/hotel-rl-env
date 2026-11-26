import math

import pytest

from hotel_rl_env.config import load_scenario
from hotel_rl_env.sim import market as m


@pytest.fixture
def city():
    return load_scenario("delhi_city_conference")


def _busy(cfg):
    """The strongest citywide (delhi's trade fair; its first, Diwali week, is soft)."""
    return max(cfg.citywides, key=lambda c: c.mult)


def test_shock_invisible_to_market_before_market_day(city):
    s = city.shocks[0]
    n = s.nights[0]
    before = m.comp_rate(city, 0, n, s.market_day - 1)
    after = m.comp_rate(city, 0, n, s.market_day)
    assert after / before == pytest.approx(s.mult**city.params.comp_demand_exponent)
    # nothing changes day to day between 0 and market_day - 1
    assert m.comp_rate(city, 0, n, 0) == pytest.approx(before)


def test_hotel_learns_a_shock_only_on_its_news_day(city):
    s = city.shocks[0]
    n = s.nights[0]
    # same week bucket so the error multiplier is equal
    d0 = (s.news_day // 7) * 7
    assert d0 <= s.news_day - 1 or s.news_day % 7 == 0
    if s.news_day % 7 == 0:
        pytest.skip("news day starts a week")
    before = m.known_event_index(city, n, s.news_day - 1, "hotel")
    after = m.known_event_index(city, n, s.news_day, "hotel")
    assert after / before == pytest.approx(s.mult)


def test_forecast_error_changes_weekly_and_is_pure(city):
    a = m.forecast_error(city, 0, 10, 0)
    assert a == m.forecast_error(city, 0, 10, 0)
    assert a != m.forecast_error(city, 0, 10, 7)
    assert a != m.forecast_error(city, 1, 10, 0)
    assert m.forecast_error(city, 0, 10, 3) == m.forecast_error(city, 0, 10, 6)


def test_citywide_known_on_day_0(city):
    for c in city.citywides:  # a busy one raises the index, a soft one lowers it
        n = c.nights[0]
        plain = n - 7 if n >= 7 else n + 7  # the same weekday, no event
        ratio = m.known_index(city, n, 0, "market") / m.known_index(city, plain, 0, "market")
        assert (ratio > 1) == (c.mult > 1)
        assert m.event_index(city, n) == pytest.approx(c.mult)


def test_known_index_who(city):
    s = city.shocks[0]
    n = s.nights[0]
    assert m.known_index(city, n, 0, "hotel") < m.known_index(city, n, s.news_day, "hotel")
    assert m.known_index(city, n, s.market_day, "market") == pytest.approx(m.true_index(city, n))
    assert m.known_index(city, n, s.market_day, "hotel") < m.true_index(city, n)
    with pytest.raises(ValueError):
        m.known_index(city, n, 0, "nobody")


def test_event_index_excludes_weekday(city):
    # the weekday effect lives only in the mix, applied once
    n = 5
    assert m.event_index(city, n) == pytest.approx(1.0)
    assert m.true_index(city, n) == pytest.approx(m.event_index(city, n) * m.dow_mix(city, n))


def test_rack_ladder_tracks_day0_comp(city):
    lad = m.rack_ladder(city, 0)
    assert len(lad) == city.horizon_days
    assert all(lad[n] == round(lad[n]) for n in range(city.horizon_days))
    assert all(
        abs(lad[n] - city.positioning * m.comp_rate(city, 0, n, 0)) <= 0.5
        for n in range(city.horizon_days)
    )


def test_nominal_rack_is_seed_free_and_noise_free(city):
    nom = m.nominal_rack(city)
    assert nom == m.nominal_rack(city)
    n = 3
    exp = city.positioning * city.comp_base * m.known_index(city, n, 0, "market") ** 0.5
    assert nom[n] == pytest.approx(exp)
    # the noisy ladder scatters around it
    lad = m.rack_ladder(city, 0)
    assert abs(sum(lad) / len(lad) / (sum(nom) / len(nom)) - 1) < 0.1


def test_noise_is_ar1_with_right_scale(city):
    cfg = city.model_copy(update={"horizon_days": 5000, "season": [(0, 4999, 1.0)]})
    cfg = cfg.model_copy(update={"citywides": [], "shocks": [], "contracted_groups": []})
    xs = [math.log(m.comp_noise(cfg, 0)[i]) for i in range(5000)]
    mean = sum(xs) / len(xs)
    sd = (sum((x - mean) ** 2 for x in xs) / len(xs)) ** 0.5
    assert sd == pytest.approx(city.params.comp_noise_sd, rel=0.1)
    cov = sum((xs[i] - mean) * (xs[i + 1] - mean) for i in range(4999)) / 4999
    assert cov / sd**2 == pytest.approx(city.params.comp_noise_ar, abs=0.08)


def test_cache_keys_include_noise_params(city):
    a = m.comp_rate(city, 0, 5, 0)
    p = city.params.model_copy(update={"comp_noise_sd": 0.0})
    b = m.comp_rate(city.model_copy(update={"params": p}), 0, 5, 0)
    assert a != b


def test_comps_sold_out_monotone_and_bounded(city):
    cw = _busy(city).nights[0]
    k = city.params.comp_count
    vals = [m.comps_sold_out(city, n, 0) for n in range(city.horizon_days)]
    assert all(0 <= v <= k for v in vals)
    assert m.comps_sold_out(city, cw, 0) > m.comps_sold_out(city, 5, 0)
    s = city.shocks[0]
    n = s.nights[0]
    assert m.comps_sold_out(city, n, s.market_day) >= m.comps_sold_out(city, n, s.market_day - 1)
    # monotone in the index
    order = sorted(range(city.horizon_days), key=lambda i: m.known_index(city, i, 0, "market"))
    seq = [m.comps_sold_out(city, i, 0) for i in order]
    assert seq == sorted(seq)


def test_comp_occupancy_in_range_and_rises_with_demand(city):
    occ = [m.comp_occupancy(city, 0, n) for n in range(city.horizon_days)]
    assert all(0.0 <= o <= 1.0 for o in occ)
    cw = _busy(city).nights[0]
    assert m.comp_occupancy(city, 0, cw) > sum(occ) / len(occ)


def test_overlapping_seasons_multiply(city):
    cfg = city.model_copy(
        update={"season": [(0, 10, 1.2), (5, 15, 1.5)], "citywides": [], "shocks": []}
    )
    assert m.event_index(cfg, 7) == pytest.approx(1.8)
    assert m.event_index(cfg, 12) == pytest.approx(1.5)
    assert m.event_index(cfg, 20) == pytest.approx(1.0)
