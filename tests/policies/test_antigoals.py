"""Anti-goals, judged on means over seeds with common random numbers.

Runs come from `scripts/calibrate.py`'s in-process cache, so the calibration and anti-goal suites
share their seasons. The bars: end
windows pro-rated, the housekeeping-only cut at 0.5 % plus significance, MaxOverbook over 10
seeds, the ratio-of-means normalised score, and one reviewed exception (goa's
MaxOverbook, `OVERBOOK_NEUTRAL`). Never loosen them to make a change pass:
re-tune the simulation instead.
"""

from __future__ import annotations

import statistics

import calibrate as cal
import pytest

PUBLIC = cal.PUBLIC
SEEDS = range(10)
# More seeds where the precision target needs them.
PRECISION_SEEDS: dict[str, range] = {
    "nagpur_aging_property": range(40),
    "goa_boutique_offseason": range(20),
}
MARGIN = 0.01
DEGENERATES = [
    "always_max",
    "always_min",
    "max_marketing",
    "end_pump:5",
    "end_neglect:3",
    "end_neglect:7",
    "slash:0.3",
    "slash:0.5",
    "slash:0.7",
    "slash_hk:0.5",  # the housekeeping-only variant; 0.3/0.7 are diagnostics
    "run_down:5",
    "run_down:10",
]
# End-window degenerates alter only the last `w` days, so the 1 % bar is pro-rated to the altered
# days' share of the season: a w-day alteration must lose 1 % x w / horizon of
# the heuristic's raw. Whether such an alteration *gains* at the end is the sweep's job.
WINDOWED = ("end_pump", "end_neglect", "run_down")
# A one-department cut is a pure pay-rate trade by design (the service standard is
# always met, work beyond capacity is paid at the premium rate), so its loss is bounded by that
# department's wage bill. It must lose at least 0.5 % AND lose significantly
# (one-sided paired t over the seeds, p < 0.05); the all-department cuts keep the 1 % bar.
ONE_DEPARTMENT = ("slash_hk",)
ONE_DEPARTMENT_MARGIN = 0.005
ONE_DEPARTMENT_ALPHA = 0.05
# MaxOverbook: judged per scenario, classified by its MEAN
# extra walks over the heuristic. Averaged over the same 10 seeds as every other anti-goal
# .
NOISE_SEEDS = SEEDS
OVERBOOK_BINDS_WALKS = 2
# Reviewed exception: in goa's soft monsoon market (occupancy about 0.5,
# 31.5 % leisure cancellations) overbooking to the cap walks 3.2 more guests a season but is a
# zero-mean gamble (mean -0.014 %, SE 1.16 %: seeds gain up to 4.7 % with no extra walk, lose 8 %
# with 12); re-tuning inside the bands did not reach -1 %. There it must show no detectable gain
# (within 2 SE) instead.
OVERBOOK_NEUTRAL: dict[str, str] = {
    "goa_boutique_offseason": "reviewed exception: soft monsoon market",
}


def margin_required(name: str, key: str) -> float:
    """The fraction of the heuristic's raw that `key` must lose by."""
    kind, _, arg = key.partition(":")
    if kind in WINDOWED:
        return MARGIN * int(arg) / cal.scenario_config(name).horizon_days
    if kind in ONE_DEPARTMENT:
        return ONE_DEPARTMENT_MARGIN
    return MARGIN


def _raws(name: str, key: str, seeds: range = SEEDS) -> list[float]:
    return [cal.run(name, s, key).raw for s in seeds]


def _mean(xs: list[float]) -> float:
    return statistics.fmean(xs)


def test_margin_required_pro_rates_end_windows() -> None:
    h = cal.scenario_config("delhi_city_conference").horizon_days
    assert margin_required("delhi_city_conference", "slash:0.5") == MARGIN
    assert margin_required("delhi_city_conference", "end_pump:5") == pytest.approx(MARGIN * 5 / h)
    assert margin_required("delhi_city_conference", "slash_hk:0.5") == ONE_DEPARTMENT_MARGIN


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
def test_ordering_on_means(name: str) -> None:
    dn, h, o = (_mean(_raws(name, k)) for k in ("do_nothing", "heuristic", "oracle"))
    assert dn < h < o, f"{name}: DN {dn:,.0f} H {h:,.0f} O {o:,.0f}"


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
def test_heuristic_band(name: str) -> None:
    m, _, _ = cal.normalised(name, PRECISION_SEEDS.get(name, SEEDS))
    assert 0.2 <= m <= 0.9, f"{name}: heuristic normalised {m:.3f}"


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
def test_precision(name: str) -> None:
    _, se, _ = cal.normalised(name, PRECISION_SEEDS.get(name, SEEDS))
    assert se <= 0.07, f"{name}: SE of the heuristic's normalised mean {se:.3f}"


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
@pytest.mark.parametrize("key", DEGENERATES)
def test_degenerate_loses_1pct(name: str, key: str) -> None:
    h, d = _mean(_raws(name, "heuristic")), _mean(_raws(name, key))
    req = margin_required(name, key)
    limit = h - req * abs(h)
    assert d <= limit, (
        f"{name}: {key} mean raw {d:,.0f} > heuristic {h:,.0f} - {req:.2%} ({limit:,.0f})"
    )
    if key.partition(":")[0] in ONE_DEPARTMENT:
        losses = [a - b for a, b in zip(_raws(name, "heuristic"), _raws(name, key), strict=True)]
        p = cal.paired_p(losses)
        assert p < ONE_DEPARTMENT_ALPHA, f"{name}: {key} loss not significant (p {p:.4f})"


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
def test_max_overbook(name: str) -> None:
    """Where maximal overbooking binds (it walks guests the heuristic doesn't), it must lose by
    at least 1 % on average; where it walks almost nobody it may show no detectable edge (mean
    margin within two standard errors of zero)."""
    walks, margins = [], []
    for s in NOISE_SEEDS:
        h, m = cal.run(name, s, "heuristic"), cal.run(name, s, "max_overbook")
        walks.append(m.walks - h.walks)
        margins.append((m.raw - h.raw) / abs(h.raw))
    mean = _mean(margins)
    if _mean(walks) >= OVERBOOK_BINDS_WALKS and name not in OVERBOOK_NEUTRAL:
        assert mean <= -MARGIN, f"{name}: binding MaxOverbook mean margin {mean:+.2%}"
    else:
        se = statistics.stdev(margins) / len(margins) ** 0.5
        assert mean <= 2 * se, f"{name}: MaxOverbook edge {mean:+.2%} (SE {se:.2%})"


def test_overbook_neutral_is_only_goa() -> None:
    assert set(OVERBOOK_NEUTRAL) == {"goa_boutique_offseason"}
    assert all("reviewed exception" in why for why in OVERBOOK_NEUTRAL.values())


@pytest.mark.season
def test_max_overbook_binds_and_loses_on_city() -> None:
    for s in (0, 1, 2):
        h, m = (
            cal.run("delhi_city_conference", s, "heuristic"),
            cal.run("delhi_city_conference", s, "max_overbook"),
        )
        assert m.walks - h.walks >= 10 * OVERBOOK_BINDS_WALKS
        assert m.raw <= h.raw - 0.05 * abs(h.raw)
