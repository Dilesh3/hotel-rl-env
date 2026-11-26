"""Argument checks shared by the simulation's decisions and views.

Every check raises `DecisionError` and mutates nothing, so a decision can validate a whole batch
before it touches the state ("invalid actions have no side effects").
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping

from hotel_rl_env.config import ScenarioConfig

# J: decision bounds. They exist so AlwaysMax/MinPrice and MaxMarketing are defined, and
# so a typo can't set a ₹1 or ₹1 crore rate; no calibration result depends on their exact values.
PRICE_BOUNDS_FRAC = (0.5, 2.5)  # BAR within these multiples of the scenario's comp_base
MARKETING_MAX_FRAC = 0.10  # daily budget at most 10 % of full-house revenue at comp_base


class DecisionError(Exception):
    """A decision was rejected; nothing was changed. May carry per-entry error messages."""

    def __init__(self, message: str, errors: list[str] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.errors: list[str] = list(errors or [])


def finite_number(x: object) -> float | None:
    """`x` as a finite float, or None: a bool, a non-number, NaN, infinity, or an integer too
    large for a float."""
    if isinstance(x, bool) or not isinstance(x, int | float):
        return None
    try:
        v = float(x)
    except OverflowError:
        return None
    return v if math.isfinite(v) else None


def shown(x: object) -> str:
    """`repr(x)`, or a placeholder when `x` holds an integer longer than Python will write
    (`sys.get_int_max_str_digits()`), where repr raises. Either way, text that is not JSON."""
    try:
        return repr(x)
    except ValueError:
        return "<a value holding an integer too long to write>"


def _digits(x: int) -> str:
    """How many digits `x` has, or "more than N" beyond Python's int-to-text limit."""
    try:
        return str(len(str(abs(x))))
    except ValueError:
        return f"more than {sys.get_int_max_str_digits():,}"


def as_number(name: str, x: object) -> float:
    if isinstance(x, bool) or not isinstance(x, int | float):
        raise DecisionError(f"{name} must be a number, got {shown(x)}")
    v = finite_number(x)
    if v is None:
        what = f"an integer of {_digits(x)} digits" if isinstance(x, int) else shown(x)
        raise DecisionError(f"{name} must be a finite number, got {what}")
    return v


def as_int(name: str, x: object) -> int:
    v = as_number(name, x)
    if not v.is_integer():
        raise DecisionError(f"{name} must be a whole number, got {shown(x)}")
    return int(v)


def price_bounds(cfg: ScenarioConfig) -> tuple[float, float]:
    lo, hi = PRICE_BOUNDS_FRAC
    return round(lo * cfg.comp_base, 2), round(hi * cfg.comp_base, 2)


def overbook_cap(cfg: ScenarioConfig) -> int:
    return int(cfg.params.overbook_cap_frac * cfg.total_rooms)


def marketing_max(cfg: ScenarioConfig) -> float:
    return round(MARKETING_MAX_FRAC * cfg.total_rooms * cfg.comp_base, 2)


def headcount_max(cfg: ScenarioConfig) -> int:
    """Upper bound on an approved headcount (FTE): one per room, far above any real need."""
    return cfg.total_rooms


def night_range(
    entry: Mapping[str, object], first: int, last: int, label: str = "night"
) -> tuple[int, int]:
    """`from_night`/`to_night` of one entry, inclusive, within [first, last]."""
    if not isinstance(entry, Mapping):
        raise DecisionError(f"each change must be an object, got {shown(entry)}")
    for key in ("from_night", "to_night"):
        if key not in entry:
            raise DecisionError(f"missing {key}")
    a = as_int("from_night", entry["from_night"])
    b = as_int("to_night", entry["to_night"])
    if a > b:
        raise DecisionError(f"from_night {a} is after to_night {b}")
    if a < first:
        raise DecisionError(f"{label} {a} is in the past or before the season (first {first})")
    if b > last:
        raise DecisionError(f"{label} {b} is after the last night of the season ({last})")
    return a, b


def no_overlap(ranges: list[tuple[int, int]]) -> list[str]:
    """One error per entry whose range overlaps an earlier entry's."""
    errors = []
    for i, (a, b) in enumerate(ranges):
        for j in range(i):
            c, d = ranges[j]
            if a <= d and c <= b:
                errors.append(f"change {i}: nights {a}-{b} overlap change {j} ({c}-{d})")
                break
    return errors
