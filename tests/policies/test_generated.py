"""Generated training scenarios keep the anti-goal ordering and stay plausible hotels
(the bands were recorded before the first training run)."""

from __future__ import annotations

import statistics

import calibrate as cal
import pytest

from hotel_rl_env.env import HotelEnv
from hotel_rl_env.scoring import baseline_results

VARIANTS = range(8)
SEED = 0
OCC_SLACK = 0.10
GOP_SLACK = 0.08


def _do_nothing_kpis(name: str) -> tuple[float, float]:
    """(occupancy, GOP margin) of the absentee GM on the variant."""
    env = HotelEnv(name)
    env.reset(SEED)
    while not env.sim.done:
        env.step({"tool": "end_day"})
    revenue = sum(led.revenue for led in env.sim.state.ledger)
    return env.diagnostics()["occupancy_avg"], env.sim.total_profit / revenue


@pytest.mark.season
@pytest.mark.parametrize("template", cal.PUBLIC)
def test_generated_variants_keep_the_ordering_and_stay_plausible(template: str) -> None:
    ranges = cal.INDIA_RANGES[template]
    raws, implausible = [], []
    for v in VARIANTS:
        name = f"gen:{template}:{v}"
        b = baseline_results(name, SEED)
        dn, h, o = (b[k].raw for k in ("do_nothing", "heuristic", "oracle"))
        assert o > dn, f"{name}: no headroom (oracle {o:,.0f} <= do-nothing {dn:,.0f})"
        raws.append((dn, h, o))
        occ, gop = _do_nothing_kpis(name)
        (olo, ohi), (glo, ghi) = ranges["occupancy"], ranges["gop_margin"]
        if not (
            olo - OCC_SLACK <= occ <= ohi + OCC_SLACK and glo - GOP_SLACK <= gop <= ghi + GOP_SLACK
        ):
            implausible.append(f"{name}: occupancy {occ:.1%}, GOP {gop:.1%}")
    assert not implausible, "\n".join(implausible)
    dn, h, o = (statistics.fmean(x) for x in zip(*raws, strict=True))
    assert dn < h < o, (dn, h, o)
