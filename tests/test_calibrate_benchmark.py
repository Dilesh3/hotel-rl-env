"""scripts/calibrate.py's benchmark rows: each baseline's KPIs beside the published Indian ranges
."""

from __future__ import annotations

import gc

import calibrate as cal
import pytest

from hotel_rl_env.sim.engine import Simulation


def test_india_ranges_cover_every_public_scenario() -> None:
    assert set(cal.INDIA_RANGES) == set(cal.PUBLIC)
    for ranges in cal.INDIA_RANGES.values():
        assert set(ranges) == {"occupancy", "adr", "gop_margin", "labour_share"}
        for lo, hi in ranges.values():
            assert 0 < lo < hi


def test_benchmark_rows_report_each_baseline() -> None:
    name, seeds = "goa_boutique_offseason", range(1)
    rows = cal.benchmark_rows(name, seeds)
    assert [r["policy"] for r in rows] == ["do_nothing", "heuristic", "oracle"]
    for r in rows:
        assert set(r) == {"policy", "occupancy", "adr", "revpar", "gop_margin", "labour_share"}
        occ, adr, _ = cal.occupancy_adr(name, seeds, r["policy"])
        assert r["occupancy"] == pytest.approx(occ) and r["adr"] == pytest.approx(adr)
        assert r["revpar"] == pytest.approx(occ * adr)
        assert r["gop_margin"] == pytest.approx(cal.gop_margin(name, seeds, policy=r["policy"]))
        assert r["labour_share"] == pytest.approx(cal.labour_share(name, seeds, r["policy"]))


def test_benchmark_markdown_sets_each_policy_beside_the_range() -> None:
    rows = [
        {
            "policy": p,
            "occupancy": o,
            "adr": 5000.0,
            "revpar": 5000.0 * o,
            "gop_margin": g,
            "labour_share": 0.05,
        }
        for p, o, g in (("do_nothing", 0.5, 0.16), ("heuristic", 0.55, 0.24), ("oracle", 0.6, 0.26))
    ]
    md = cal.benchmark_markdown("goa_boutique_offseason", rows)
    lines = md.splitlines()
    assert lines[0] == "| goa_boutique_offseason | Indian range | do-nothing | heuristic | oracle |"
    assert "| Occupancy | 40-60 % | 50.0 % | 55.0 % | 60.0 % |" in lines
    assert "| ADR | ₹4,000-7,000 | ₹5,000 | ₹5,000 | ₹5,000 |" in lines
    assert "| RevPAR | - | ₹2,500 | ₹2,750 | ₹3,000 |" in lines
    assert "| GOP margin | 10-25 % | 16.0 % | 24.0 % | 26.0 % |" in lines


def _live_simulations() -> int:
    gc.collect()
    return sum(isinstance(o, Simulation) for o in gc.get_objects())


def test_run_is_cached_and_keeps_no_simulation_alive() -> None:
    """The season suites share `run`'s in-process cache; a cache that kept each
    finished Simulation alive ran a full `pytest` out of memory."""
    key = ("goa_boutique_offseason", 997, "do_nothing")
    before = _live_simulations()
    first = cal.run(*key)
    assert _live_simulations() == before
    assert cal.run(*key) is first
