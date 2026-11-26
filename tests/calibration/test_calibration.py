"""Calibration targets.

Every number here was recorded before tuning (the Indian bands come from published
hotel-industry ranges). Seasons are cached in-process by `calibrate.run`, so the tests of one
module share their runs.
"""

from __future__ import annotations

import calibrate as cal
import pytest

from hotel_rl_env.config import load_scenario
from hotel_rl_env.sim import guests

PUBLIC = cal.PUBLIC
SEEDS = range(10)
ROBUST_SEED = 0  # the decisive-row robustness tests run one seed

# The Indian ranges: the GOP, occupancy, ADR and
# labour-share bands are those ranges, read from the one table.
_RANGES = cal.INDIA_RANGES
GOP_BAND = {n: r["gop_margin"] for n, r in _RANGES.items()}
POLICY_GOP_SLACK = 0.10  # heuristic and oracle GOP lie in [band lo, band hi + 0.10] (observation 9)
OOO_BAND = {"nagpur_aging_property": (0.03, 0.08)}  # deferred maintenance; others 1-3 %
CANCEL_TARGET = {"leisure": 0.325, "corporate": 0.155}  # mid of 30-35 % / 12-19 %
LATE_WASH_TARGET = {"leisure": 0.03, "corporate": 0.06}
CANCEL_TOL, LATE_WASH_TOL = 0.03, 0.01
OCC_BAND = {n: r["occupancy"] for n, r in _RANGES.items()}
ADR_BAND = {n: r["adr"] for n, r in _RANGES.items()}  # do-nothing, heuristic and oracle
ADR_COMP_BAND = (0.80, 1.20)  # do-nothing ADR / mean comp rate (rack = positioning x comp)
LABOUR_SHARE_BAND = {n: r["labour_share"] for n, r in _RANGES.items()}  # rooms division
V_COMP_BAND = (0.15, 0.50)  # V / comp base
# the long-stay resort may sit at most 0.25 of the comp base
# off the others
V_COMP_MAX_OFF_RESORT = 0.25
PREMIUM_SHARE_BAND = (0.20, 0.30)
# delhi_city_conference is 70 % corporate and marketing lifts leisure shoppers only, so
# its optimum sits lower; the others keep 1-2.5 %.
MARKETING_BAND = {"delhi_city_conference": (0.005, 0.025)}
VALUE_AGAINST = {"nagpur_aging_property": "stay_score_mean"}  # see test_value_calibration
NEGLECT_MIN = 1.6  # "breakdowns roughly double" without PM, non-aging scenarios


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
def test_do_nothing_gop_band(name: str) -> None:
    lo, hi = GOP_BAND[name]
    assert lo <= cal.gop_margin(name, SEEDS) <= hi


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
@pytest.mark.parametrize("policy", ["heuristic", "oracle"])
def test_policy_gop_band(name: str, policy: str) -> None:
    """Observation 9: a good manager's margin is neither extremely low nor extremely high."""
    lo, hi = GOP_BAND[name]
    assert lo <= cal.gop_margin(name, SEEDS, policy=policy) <= hi + POLICY_GOP_SLACK


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
def test_rooms_labour_share(name: str) -> None:
    lo, hi = LABOUR_SHARE_BAND[name]
    assert lo <= cal.labour_share(name, SEEDS) <= hi


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
def test_ooo_band(name: str) -> None:
    lo, hi = OOO_BAND.get(name, (0.01, 0.03))
    assert lo <= cal.ooo_share(name, SEEDS) <= hi


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
def test_cancellation_targets(name: str) -> None:
    for seg, target in CANCEL_TARGET.items():
        assert abs(cal.stat(name, f"cancel_{seg}", SEEDS) - target) <= CANCEL_TOL, seg
    for seg, target in LATE_WASH_TARGET.items():
        assert abs(cal.stat(name, f"late_wash_{seg}", SEEDS) - target) <= LATE_WASH_TOL, seg


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
def test_value_calibration(name: str) -> None:
    """nagpur_aging_property compares value with the stays' overall quality: its worn rooms (the
    scenario's premise) put quality below cleanliness and service by design."""
    against = VALUE_AGAINST.get(name, "clean_service_mean")
    assert abs(cal.value_bias(name, SEEDS, against)) <= 0.1
    assert cal.stat(name, "not_worth_share", SEEDS) <= 0.15


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
def test_reference_bias(name: str) -> None:
    assert abs(cal.reference_bias(name, SEEDS)) <= 0.01


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
def test_soft_night_optimum(name: str) -> None:
    x, _ = cal.soft_night_optimum(load_scenario(name))
    assert 0.85 <= x <= 1.0


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
def test_marketing_optimum(name: str) -> None:
    opt, _ = cal.marketing_optimum(name, range(4))
    lo, hi = MARKETING_BAND.get(name, (0.01, 0.025))
    assert lo <= opt <= hi


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
def test_agent_priced_share(name: str) -> None:
    assert cal.stat(name, "agent_priced_share", SEEDS) >= 0.40


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
def test_occupancy_and_adr_plausible(name: str) -> None:
    occ, adr, adr_ratio = cal.occupancy_adr(name, SEEDS)
    lo, hi = OCC_BAND[name]
    assert lo <= occ <= hi
    assert ADR_COMP_BAND[0] <= adr_ratio <= ADR_COMP_BAND[1]
    assert ADR_BAND[name][0] <= adr <= ADR_BAND[name][1]


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
@pytest.mark.parametrize("policy", ["heuristic", "oracle"])
def test_policy_adr_band(name: str, policy: str) -> None:
    _, adr, _ = cal.occupancy_adr(name, SEEDS, policy=policy)
    assert ADR_BAND[name][0] <= adr <= ADR_BAND[name][1]


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
def test_premium_share(name: str) -> None:
    lo, hi = PREMIUM_SHARE_BAND
    assert lo <= cal.premium_share(name, SEEDS) <= hi


@pytest.mark.season
@pytest.mark.parametrize("name", [n for n in PUBLIC if n != "nagpur_aging_property"])
def test_breakdowns_roughly_double_under_neglect(name: str) -> None:
    assert cal.neglect_ratio(name, SEEDS) >= NEGLECT_MIN


@pytest.mark.parametrize("name", PUBLIC)
def test_v_in_range(name: str) -> None:
    """V / comp base in
    [0.15, 0.50], and at most 0.25 off the long-stay resort."""
    cfg = load_scenario(name)
    lo, hi = V_COMP_BAND
    ratio = guests.guest_star_value(cfg) / cfg.comp_base
    assert lo <= ratio <= hi
    if name != "udaipur_resort_peak":
        assert ratio <= V_COMP_MAX_OFF_RESORT


# ---------------------------------------------------------------------------- robustness


def _beats(name: str, ov: str, worse: str, better: str = "heuristic") -> bool:
    return cal.run(name, ROBUST_SEED, better, ov).raw > cal.run(name, ROBUST_SEED, worse, ov).raw


def _ordering(name: str, ov: str) -> None:
    assert _beats(name, ov, "do_nothing"), "heuristic <= do-nothing"
    assert _beats(name, ov, "heuristic", "oracle"), "oracle <= heuristic"


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
@pytest.mark.parametrize("premium", [1.25, 2.0])
@pytest.mark.parametrize("floor", [0.9, 1.0])
def test_labour_sign_robust(name: str, premium: float, floor: float) -> None:
    """The heuristic beats each headcount degenerate at every premium rate and paid floor."""

    ov = cal.overrides_json({"premium_rate": premium, "paid_floor": floor})
    for key in cal.HEADCOUNT_DEGENERATES:
        assert _beats(name, ov, key), key


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
@pytest.mark.parametrize("weight", [2.0, 4.0])
def test_walk_weight_robust(name: str, weight: float) -> None:
    """Decisive row: walk weight 2-4 keeps the ordering and MaxOverbook losing where
    it binds (walks at least 2 more guests than the heuristic; a reviewed exception
    judges non-binding overbooking on "no detectable edge", where the walk weight cannot act)."""
    ov = cal.overrides_json({"walk_weight": weight})
    _ordering(name, ov)
    h = cal.run(name, ROBUST_SEED, "heuristic", ov)
    m = cal.run(name, ROBUST_SEED, "max_overbook", ov)
    if m.walks - h.walks >= 2:
        assert m.raw < h.raw


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
@pytest.mark.parametrize("scale", [0.75, 1.25])
def test_refund_boundary_robust(name: str, scale: float) -> None:
    """Decisive row: the refund thresholds (the refund/ignore boundary) within +-25 % keep the
    ordering and RunDown (complaints ignored) losing."""
    base = load_scenario(name).params.refund_threshold_frac
    ov = cal.overrides_json({"refund_threshold_frac": {k: v * scale for k, v in base.items()}})
    _ordering(name, ov)
    for key in ("run_down:5", "run_down:10"):
        assert _beats(name, ov, key), key


@pytest.mark.season
@pytest.mark.parametrize("name", PUBLIC)
@pytest.mark.parametrize("cost", [7500.0, 20000.0])
def test_recruiting_cost_robust(name: str, cost: float) -> None:
    """Decisive row: recruiting ₹7,500-20,000 keeps the ordering and every headcount
    degenerate losing."""
    ov = cal.overrides_json({"recruit_cost": cost})
    _ordering(name, ov)
    for key in cal.HEADCOUNT_DEGENERATES:
        assert _beats(name, ov, key), key
