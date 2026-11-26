"""Generated training scenarios: procedural variants of a public scenario (RL design doc).

`gen:<template>:<seed>` names a variant of the public scenario `template`, so every tool that
takes a scenario name (the env, the baselines, `play`, trajectories and the viewer) takes it too,
and a trajectory records exactly which variant it played. A policy trained on the four public
scenarios alone could memorise them (the summit always comes on nights 32-34); a variant keeps the
hotel and its market but moves what a manager cannot know in advance. Ranges are judgment calls
(J), kept near the calibrated template so a variant stays a plausible Indian hotel:

- The season window starts up to `WINDOW_SHIFT` days earlier or later. The real calendar slides
  under it: the season curve, citywides, contracted group nights and quit shocks move by the same
  days (clipped to the season), and the weekday of night 0 changes with the start date.
- Each hidden shock of the template is redrawn: a new first night wherever its market lead, news
  lead and length fit, and a size `mult ** U(0.8, 1.25)` (the same side of 1). With probability
  `EXTRA_SHOCK_PROB` the variant gets one more hidden shock from `EXTRA_SHOCKS`, announced in the
  inbox with probability `EXTRA_NEWS_PROB`.
- Shoppers per segment x U(0.9, 1.1); a price level x U(0.92, 1.08) on every rupee level of the
  market (comp base, premium differential, fixed cost, marketing, ancillary spend, contracted
  rates and ancillaries); headcount -1..+1 per department (at least 1); room condition +-0.03;
  group requests x U(0.7, 1.3).
- Mechanics constants (`params`), the calibrated reference score and the staffing standards are
  the template's.

The generator works on the template's raw YAML mapping, so `config.load_scenario` can call it and
validate the result like any scenario file. Only public templates are accepted (the caller checks
the name before reading anything; a held-out file is never read).
"""

from __future__ import annotations

import copy
import datetime
import re
from typing import Any

import numpy as np

from hotel_rl_env.rng import stream

GEN_PREFIX = "gen:"
NAME_FORM = "gen:<template>:<seed>"
WINDOW_SHIFT = 7  # days
SHOCK_SIZE_EXP = (0.8, 1.25)
SHOPPERS = (0.9, 1.1)
PRICE_LEVEL = (0.92, 1.08)
CONDITION_SHIFT = 0.03
GROUP_RATE = (0.7, 1.3)
EXTRA_SHOCK_PROB = 0.5
EXTRA_NEWS_PROB = 0.75
# (name, smallest mult, largest mult): local demand shocks any Indian market can see
EXTRA_SHOCKS: tuple[tuple[str, float, float], ...] = (
    ("state_holiday_rush", 1.25, 1.6),
    ("regional_festival", 1.2, 1.5),
    ("highway_closure", 0.65, 0.85),
    ("competitor_flash_sale", 0.75, 0.9),
)
EXTRA_NIGHTS = (2, 4)
EXTRA_MARKET_LEAD = (3, 8)  # days the comp set prices it in before its first night
_MONEY = ("comp_base", "premium_differential", "fixed_cost_per_day", "start_marketing")


class ScenarioNameError(ValueError):
    """A malformed generated scenario name (the CLI reports it like an unknown scenario)."""


def parse_name(name: str) -> tuple[str, int] | None:
    """(template, seed) of a generated name; None for any other name. A malformed generated name
    raises `ScenarioNameError`."""
    if not name.startswith(GEN_PREFIX):
        return None
    parts = name[len(GEN_PREFIX) :].split(":")
    if len(parts) != 2 or not parts[0] or not re.fullmatch(r"[0-9]+", parts[1]):
        raise ScenarioNameError(
            f"a generated scenario is named {NAME_FORM} (seed a whole number >= 0), not {name!r}"
        )
    return parts[0], int(parts[1])


def name_of(template: str, seed: int) -> str:
    return f"{GEN_PREFIX}{template}:{seed}"


def generate(raw: dict[str, Any], template: str, seed: int) -> dict[str, Any]:
    """The raw mapping of variant `seed` of `template` (whose raw YAML mapping is `raw`)."""
    rng = stream(seed, "scenario_gen", template)
    out = copy.deepcopy(raw)
    h = int(out["horizon_days"])
    out["name"] = name_of(template, seed)
    out["heldout"] = False
    out["description"] = f"{raw.get('description', '')} Generated variant {seed} of {template}."

    k = int(rng.integers(-WINDOW_SHIFT, WINDOW_SHIFT + 1))
    _shift_calendar(out, k, h)
    out["shocks"] = [_redraw(s, h, rng) for s in out.get("shocks", [])]
    if rng.random() < EXTRA_SHOCK_PROB:
        out["shocks"].append(_extra_shock(h, rng))

    out["base_shoppers"] = {
        s: round(float(v) * rng.uniform(*SHOPPERS), 2) for s, v in out["base_shoppers"].items()
    }
    level = rng.uniform(*PRICE_LEVEL)
    for key in _MONEY:
        out[key] = round(float(out[key]) * level)
    if "ancillary_per_room_night" in out:
        out["ancillary_per_room_night"] = round(float(out["ancillary_per_room_night"]) * level)
    for g in out.get("contracted_groups", []):
        g["rate"] = round(float(g["rate"]) * level)
        if "ancillary" in g:
            g["ancillary"] = round(float(g["ancillary"]) * level)
    out["start_headcount"] = {
        d: max(1, int(n) + int(rng.integers(-1, 2))) for d, n in out["start_headcount"].items()
    }
    shift = rng.uniform(-CONDITION_SHIFT, CONDITION_SHIFT)
    c0, c1 = (min(1.0, max(0.0, float(c) + shift)) for c in out["start_condition"])
    out["start_condition"] = [round(c0, 3), round(c1, 3)]
    out["group_rate_per_week"] = round(
        float(out["group_rate_per_week"]) * rng.uniform(*GROUP_RATE), 3
    )
    return out


def _shift_calendar(out: dict[str, Any], k: int, h: int) -> None:
    """Start the season `k` days later (earlier if negative): calendar-tied nights move by -k."""
    if out.get("start_date") is not None:
        out["start_date"] = out["start_date"] + datetime.timedelta(days=k)
    out["start_weekday"] = (int(out.get("start_weekday", 0)) + k) % 7

    season = []
    for a, b, m in out["season"]:
        lo, hi = max(a - k, 0), min(b - k, h - 1)
        if lo <= hi:
            season.append([lo, hi, m])
    if not season:  # cannot happen for a shift of a week; keep the nearest piece
        season = [[0, h - 1, out["season"][0 if k > 0 else -1][2]]]
    season[0][0], season[-1][1] = 0, h - 1  # the template's edge pieces extend over the gap
    out["season"] = season

    citywides = []
    for c in out.get("citywides", []):
        lo, hi = max(c["nights"][0] - k, 0), min(c["nights"][1] - k, h - 1)
        if lo <= hi:
            citywides.append({**c, "nights": [lo, hi]})
    out["citywides"] = citywides

    groups = []
    for g in out.get("contracted_groups", []):
        nights = {int(n) - k: r for n, r in g["nights"].items() if 0 <= int(n) - k < h}
        if nights:
            groups.append({**g, "nights": nights})
    out["contracted_groups"] = groups

    out["quit_shocks"] = [
        [min(max(int(d) - k, 0), h - 1), dept, mult] for d, dept, mult in out.get("quit_shocks", [])
    ]


def _redraw(shock: dict[str, Any], h: int, rng: np.random.Generator) -> dict[str, Any]:
    """The shock at a new first night (same length, market lead and news lead) and size."""
    a, b = shock["nights"]
    length, market_lead = b - a + 1, a - shock["market_day"]
    first = int(rng.integers(market_lead, h - length + 1))
    out = {**shock, "nights": [first, first + length - 1], "market_day": first - market_lead}
    if shock.get("news_day") is not None:
        out["news_day"] = first - (a - shock["news_day"])
    out["mult"] = round(float(shock["mult"]) ** rng.uniform(*SHOCK_SIZE_EXP), 4)
    return out


def _extra_shock(h: int, rng: np.random.Generator) -> dict[str, Any]:
    name, lo, hi = EXTRA_SHOCKS[int(rng.integers(len(EXTRA_SHOCKS)))]
    length = int(rng.integers(EXTRA_NIGHTS[0], EXTRA_NIGHTS[1] + 1))
    lead = int(rng.integers(EXTRA_MARKET_LEAD[0], EXTRA_MARKET_LEAD[1] + 1))
    first = int(rng.integers(lead, h - length + 1))
    out: dict[str, Any] = {
        "name": name,
        "nights": [first, first + length - 1],
        "mult": round(float(rng.uniform(lo, hi)), 4),
        "market_day": first - lead,
    }
    if rng.random() < EXTRA_NEWS_PROB:  # the inbox hears of it between the market and the night
        out["news_day"] = first - int(rng.integers(0, lead))
    return out
