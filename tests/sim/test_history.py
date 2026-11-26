"""Last season's history."""

from __future__ import annotations

from hotel_rl_env.config import SEGMENTS, load_scenario
from hotel_rl_env.sim import history


def test_last_season_has_no_shocks_and_is_deterministic():
    cfg = load_scenario("delhi_city_conference")
    assert cfg.shocks
    a = history.last_season(cfg, 0)
    assert a == history.last_season(cfg, 0)
    history._CACHE.clear()
    assert a == history.last_season(cfg, 0)  # recomputed, not just cached
    assert a == history.last_season(cfg.model_copy(update={"shocks": []}), 0)
    assert a != history.last_season(cfg, 1)


def test_last_season_report_contents():
    cfg = load_scenario("delhi_city_conference")
    ls = history.last_season(cfg, 0)
    assert [n["night"] for n in ls["nights"]] == list(range(cfg.horizon_days))
    for n in ls["nights"]:
        assert 0 <= n["occupancy"] <= 1 and n["adr"] > 0
        lead = n["on_books_by_lead"]
        # (a multi-night stay is on the books for its later nights beyond lead 90)
        assert len(lead) == 91 and lead[0] >= lead[30] >= lead[90] >= 0
    curve = ls["pickup_curve"]
    assert curve["0"] == 1.0 and curve["0"] >= curve["7"] >= curve["30"] >= curve["90"]
    for seg in SEGMENTS:
        assert set(ls["cancellations"][seg]) == {"0-3", "4-14", "15-30", "31+"}
        assert 0 < ls["late_wash"][seg] < 0.2
    # long-lead leisure bookings cancel more than short-lead ones
    lc = ls["cancellations"]["leisure"]
    assert lc["31+"]["cancel_rate"] > lc["0-3"]["cancel_rate"]
    gw = ls["group_wash"]
    assert gw["blocks"] == 1 and gw["room_nights_blocked"] == 60
    assert 0 <= gw["wash"] < 0.31
    assert ls["marketing"]["daily_mean"] == cfg.start_marketing


def test_last_season_returns_a_copy():
    cfg = load_scenario("goa_boutique_offseason")
    ls = history.last_season(cfg, 0)
    ls["nights"][0]["adr"] = -1
    assert history.last_season(cfg, 0)["nights"][0]["adr"] != -1


def test_wash_by_days_out_shrinks_towards_arrival():
    """The wash from 3 days out, 1 day out and on the arrival day itself. No booking cancels on
    its arrival day, so the day-of wash is the no-show rate of what is on the books that morning:
    what a full house actually loses, since earlier cancellations can be resold."""
    cfg = load_scenario("delhi_city_conference")
    ls = history.last_season(cfg, 0)
    w = ls["wash_by_days_out"]
    assert set(w) == {"3", "1", "0"}
    for seg in SEGMENTS:
        assert w["3"][seg] == ls["late_wash"][seg]
        assert w["3"][seg] > w["1"][seg] > w["0"][seg] > 0
        assert w["0"][seg] < 0.03


def test_last_season_cache_is_bounded(monkeypatch) -> None:
    """Training builds envs over many seeds in one process: the cache keeps the most recent
    HISTORY_CACHE_SIZE (config, seed) pairs and still returns equal reports."""
    monkeypatch.setattr(history, "HISTORY_CACHE_SIZE", 4)
    monkeypatch.setattr(history, "_CACHE", type(history._CACHE)())
    cfg = load_scenario("goa_boutique_offseason")
    first = history.last_season(cfg, 0)
    for seed in range(1, 7):
        history.last_season(cfg, seed)
    assert len(history._CACHE) <= history.HISTORY_CACHE_SIZE
    assert history.last_season(cfg, 0) == first  # evicted, recomputed identically


def test_history_releases_multi_night_no_shows() -> None:
    """A no-show leaves the books on its arrival day for every night of its stay (as the views
    count it), not only for the arrival night."""
    from hotel_rl_env.sim.state import Booking

    b = Booking(
        id=1,
        segment="leisure",
        room_type="standard",
        arrival=0,
        nights=3,
        rates=[5000.0] * 3,
        booked_day=-30,
        cancel_day=None,
        no_show=True,
        status="no_show",
    )
    assert history._on_books_days(b, 0) == (-29, 0)
    assert history._on_books_days(b, 2) == (-29, 0)
