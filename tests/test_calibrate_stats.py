"""The statistics behind the anti-goal and end-sweep verdicts (scripts/calibrate.py), against
reference values (Student-t tails from standard tables, computed to 4+ digits)."""

from __future__ import annotations

import math

import pytest
from calibrate import holm, paired_p, se, t_sf


@pytest.mark.parametrize(
    ("t", "df", "p"),
    [
        (0.0, 5, 0.5),
        (1.0, 1, 0.25),  # Cauchy: 1/2 - atan(1)/pi
        (2.0, 10, 0.036694),
        (1.812461, 10, 0.05),
        (2.262157, 9, 0.025),
        (3.249836, 9, 0.005),
        (1.644854, 100_000, 0.05),  # tends to the normal tail
        (-2.0, 10, 1 - 0.036694),
    ],
)
def test_t_sf_matches_reference_tails(t: float, df: int, p: float) -> None:
    assert t_sf(t, df) == pytest.approx(p, abs=2e-6)


def test_paired_p_is_one_sided_and_handles_no_spread() -> None:
    diffs = [1.0, 2.0, 3.0, 4.0]  # mean 2.5, sd 1.29099, t = sqrt(15) on 3 df
    u = math.sqrt(15) / math.sqrt(3)  # the 3-df tail in closed form
    p = 0.5 - (math.atan(u) + u / (1 + u * u)) / math.pi
    assert paired_p(diffs) == pytest.approx(p, abs=1e-9)
    assert paired_p([-d for d in diffs]) == pytest.approx(1 - p, abs=1e-9)
    assert paired_p([1.0, 1.0, 1.0]) == 0.0
    assert paired_p([0.0, 0.0]) == 1.0


def test_holm_steps_down_and_stops_at_the_first_failure() -> None:
    # sorted 0.01 <= 0.05/4, 0.012 <= 0.05/3, 0.03 > 0.05/2: stop (0.04 is not rejected either)
    assert holm([0.03, 0.01, 0.04, 0.012]) == [False, True, False, True]
    assert holm([0.001, 0.002]) == [True, True]
    assert holm([0.2, 0.001]) == [False, True]
    assert holm([]) == []


def test_se_of_one_value_is_undefined() -> None:
    assert math.isnan(se([3.0]))
    assert se([1.0, 3.0]) == pytest.approx(1.0)


def test_trajectory_actions_reads_the_step_records() -> None:
    from calibrate import trajectory_actions

    recs = [
        {"type": "meta"},
        {"type": "step", "day": 0, "tool": "set_marketing_budget", "args": {"daily_amount": 1}},
        {"type": "step", "day": 0, "tool": None},  # a turn with no call
        {"type": "step", "day": 1, "tool": "end_day"},
        {"type": "day_end", "day": 1},
    ]
    assert trajectory_actions(recs) == [
        (0, {"tool": "set_marketing_budget", "args": {"daily_amount": 1}}),
        (1, {"tool": "end_day", "args": {}}),
    ]
