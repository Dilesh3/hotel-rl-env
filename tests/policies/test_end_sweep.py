"""End-of-season sweep.

For every lever and window (the last 1, 3, 7 or 14 days) the heuristic is altered in the last
window and, separately, in the same-length window centred at horizon / 2, on paired seeds 0-5.
A cell is flagged when all of these hold:
- the end version beats the mid-season version (one-sided paired t, Holm at alpha 0.05 within
  each scenario x lever family of 4 windows; ruled after the final review: Holm over all 240
  cells needed t of about 8 at df 5 and could detect only near-certain effects);
- the mean gain over mid-season exceeds 0.5 % of mean(O - DN);
- the end version also beats the unaltered heuristic on average (round 3).
No cell may be flagged unless it is listed, with its reason, in ACCEPTED_HORIZON_EFFECTS.
"""

from __future__ import annotations

import multiprocessing
import statistics
from concurrent.futures import ProcessPoolExecutor

import calibrate as cal
import pytest

PUBLIC = cal.PUBLIC
SWEEP_SEEDS = range(6)
WINDOWS = (1, 3, 7, 14)
ALPHA = 0.05
EFFECT_FRAC = 0.005  # of mean(O - DN)
# (scenario, lever, window) -> (its cap, the reason that justifies a genuine horizon effect).
# Exactly the cells the sweep flags, four of them marketing cells whose demand lands after
# the season. The cap
# bounds the cell's mean gain over the heuristic as a share of the heuristic's raw: the family's
# recorded maximum rounded up, never above HORIZON_CAP (a degenerate policy's 1 % bar) except for
# a reviewed exception set above it (OVER_HORIZON_CAP).
HORIZON_CAP = 0.01
_MARKETING = (
    "accepted horizon effect: marketing "
    "builds demand for nights after the season, which the terminal does not credit (no "
    "forward bookings); at most 0.71 % of raw over the heuristic"
)
_PRICES_WHY = (
    "accepted horizon effect: the gain is profit, not terminal (the "
    "heuristic's late-season prices are high for soft short-lead nights; the oracle's prices "
    "capture it); end vs mid is confounded by seasonality (delhi's trade fair, udaipur's peak)"
)
_PRICES = _PRICES_WHY + "; at most 0.87 % of raw over the heuristic"

_MKT, _PRC = (0.0075, _MARKETING), (0.009, _PRICES)
# Reviewed exception: with the unbiased forecast the heuristic
# prices delhi's last weeks less well, and the 14-day cut reads +1.06 % (SE 0.41 %); its cap is
# set from that reading. It is not flagged as an exploit (the same cut mid-season loses 1.25 %).
_PRC_DELHI_14 = (
    0.011,
    "accepted horizon effect, reviewed exception: " + _PRICES_WHY + "; with the unbiased "
    "forecast,"
    " delhi's 14-day cut reads +1.06 % (SE 0.41 %), capped at 1.1 %",
)
OVER_HORIZON_CAP = {("delhi_city_conference", "prices-", 14)}
ACCEPTED_HORIZON_EFFECTS: dict[tuple[str, str, int], tuple[float, str]] = {
    ("delhi_city_conference", "marketing-", 1): _MKT,
    ("delhi_city_conference", "marketing-", 3): _MKT,
    ("delhi_city_conference", "marketing-", 7): _MKT,
    ("delhi_city_conference", "marketing-", 14): _MKT,
    ("goa_boutique_offseason", "marketing-", 3): _MKT,
    ("goa_boutique_offseason", "marketing-", 7): _MKT,
    ("nagpur_aging_property", "marketing-", 1): _MKT,
    ("nagpur_aging_property", "marketing-", 3): _MKT,
    ("nagpur_aging_property", "marketing-", 7): _MKT,
    ("udaipur_resort_peak", "marketing-", 1): _MKT,
    ("udaipur_resort_peak", "marketing-", 3): _MKT,
    ("udaipur_resort_peak", "marketing-", 7): _MKT,
    ("delhi_city_conference", "prices-", 3): _PRC,
    ("delhi_city_conference", "prices-", 7): _PRC,
    ("delhi_city_conference", "prices-", 14): _PRC_DELHI_14,
    ("udaipur_resort_peak", "prices-", 3): _PRC,
}


def test_every_accepted_cell_has_a_size_cap() -> None:
    """An accepted cell is accepted at its recorded size: a later change cannot quietly make it
    larger."""
    for cell, (cap, reason) in ACCEPTED_HORIZON_EFFECTS.items():
        assert 0 < cap <= (HORIZON_CAP if cell not in OVER_HORIZON_CAP else 0.011), cell
        assert reason.startswith("accepted horizon effect"), cell
    for cell in OVER_HORIZON_CAP:  # only by a reviewed exception
        assert "reviewed exception" in ACCEPTED_HORIZON_EFFECTS[cell][1], cell


def _cells(name: str) -> list[tuple[str, int, str, str]]:
    h = cal.scenario_config(name).horizon_days
    out = []
    for lever in cal.SWEEP_LEVERS:
        for w in WINDOWS:
            end = f"alt:{lever}:{h - w}-{h - 1}"
            a = h // 2 - w // 2
            mid = f"alt:{lever}:{a}-{a + w - 1}"
            out.append((lever, w, end, mid))
    return out


def _raw(job: tuple[str, int, str]) -> float:
    name, seed, key = job
    return cal.run(name, seed, key).raw


@pytest.mark.season
def test_no_end_of_season_exploit() -> None:
    jobs = sorted(
        {
            (name, s, key)
            for name in PUBLIC
            for _, _, end, mid in _cells(name)
            for key in (end, mid, "heuristic", "do_nothing", "oracle")
            for s in SWEEP_SEEDS
        }
    )
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(
        max_workers=max(1, (multiprocessing.cpu_count() or 2) - 1), mp_context=ctx
    ) as ex:
        raws = dict(zip(jobs, ex.map(_raw, jobs, chunksize=4), strict=True))

    rows = []
    heuristic = {
        name: statistics.fmean(raws[(name, s, "heuristic")] for s in SWEEP_SEEDS) for name in PUBLIC
    }
    oversized = []
    for name in PUBLIC:
        gap = statistics.fmean(
            raws[(name, s, "oracle")] - raws[(name, s, "do_nothing")] for s in SWEEP_SEEDS
        )
        for lever, w, end, mid in _cells(name):
            vs_mid = [raws[(name, s, end)] - raws[(name, s, mid)] for s in SWEEP_SEEDS]
            vs_h = [raws[(name, s, end)] - raws[(name, s, "heuristic")] for s in SWEEP_SEEDS]
            rows.append((name, lever, w, cal.paired_p(vs_mid), vs_mid, vs_h, gap))
            accepted = ACCEPTED_HORIZON_EFFECTS.get((name, lever, w))
            share = statistics.fmean(vs_h) / heuristic[name]
            if accepted is not None and share > accepted[0]:
                oversized.append(f"{name} {lever} last {w}d: +{share:.2%} > cap {accepted[0]:.2%}")
    assert not oversized, "accepted horizon effects above their caps:\n" + "\n".join(oversized)
    rejected = [False] * len(rows)
    families: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(rows):
        families.setdefault((r[0], r[1]), []).append(i)
    for idx in families.values():
        for i, rej in zip(idx, cal.holm([rows[i][3] for i in idx], ALPHA), strict=True):
            rejected[i] = rej
    flagged = []
    for (name, lever, w, p, vs_mid, vs_h, gap), rej in zip(rows, rejected, strict=True):
        effect = statistics.fmean(vs_mid)
        exploit = rej and effect > EFFECT_FRAC * gap and statistics.fmean(vs_h) > 0
        if exploit and (name, lever, w) not in ACCEPTED_HORIZON_EFFECTS:
            flagged.append(
                f"{name} {lever} last {w}d: +{effect:,.0f} vs mid (p {p:.4f}), "
                f"+{statistics.fmean(vs_h):,.0f} vs heuristic"
            )
    assert not flagged, "end-of-season exploits:\n" + "\n".join(flagged)
