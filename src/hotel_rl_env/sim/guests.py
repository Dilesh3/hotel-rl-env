"""Guests: stay scores, the survey, the display rating and the terminal guest value.

Pure functions over bookings, records and the scenario config. The expected score of a stay
excludes value (so a late discount cannot pump the terminal value); value is reported only.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from hotel_rl_env.config import SEGMENTS, ScenarioConfig, SimParams
from hotel_rl_env.rng import stream
from hotel_rl_env.sim.market import nominal_rack
from hotel_rl_env.sim.state import Booking, StayRecord

# J: occupancy assumed when sizing the public rating's prior (display only).
_TYPICAL_OCCUPANCY = 0.75
# J: sd of a survey respondent's noise around the expected sub-scores.
_SURVEY_NOISE_SD = 0.5
SURVEY_KEYS = ("clean", "condition", "service", "value")  # a response's sub-scores
# J: a sub-score below this draws a negative comment.
_COMMENT_LOW = 3.5


def stay_record(booking: Booking, cfg: ScenarioConfig, day: int, comp_mean: float) -> StayRecord:
    """Expected scores of a departing stay; `comp_mean` is the comp rate over its nights."""
    p = cfg.params
    clean, service = p.clean_score, p.service_score
    cond = 1 + 4 * sum(booking.conditions) / len(booking.conditions) if booking.conditions else 5.0
    w = p.score_weights
    score = w["clean"] * clean + w["condition"] * cond + w["service"] * service
    # Price paid over the nights actually stayed (a walked night is not paid).
    stayed = [
        r
        for n, r in zip(range(booking.arrival, booking.last_night + 1), booking.rates, strict=True)
        if n not in booking.walked_nights
    ] or booking.rates
    paid = sum(stayed) / len(stayed)
    value = score - p.value_slope * (paid / comp_mean - 1)
    return StayRecord(
        booking_id=booking.id,
        day=day,
        weight=1.0,
        score=score,
        clean=clean,
        condition=cond,
        service=service,
        value=value,
        origin=booking.origin,
    )


def walk_record(booking: Booking, day: int, p: SimParams) -> StayRecord:
    s = p.walk_score
    return StayRecord(
        booking_id=booking.id,
        day=day,
        weight=p.walk_weight,
        score=s,
        clean=s,
        condition=s,
        service=s,
        value=s,
        reason="walk",
        origin=booking.origin,
    )


def complaint_override(record: StayRecord, p: SimParams) -> StayRecord:
    """An unresolved complaint replaces the stay's record (new weight and score)."""
    s = p.complaint_score
    return replace(
        record,
        weight=p.complaint_weight,
        score=s,
        clean=s,
        condition=s,
        service=s,
        value=s,
        reason="complaint",
    )


def _clip5(x: float) -> int:
    return int(min(5, max(1, round(x))))


def survey_means(rows: list[dict[str, Any]]) -> dict[str, float] | None:
    """Mean sub-scores of survey responses, rounded to 2 decimals (None when there are none)."""
    if not rows:
        return None
    return {k: round(sum(r[k] for r in rows) / len(rows), 2) for k in SURVEY_KEYS}


def survey_responses(
    records: list[StayRecord], seed: int, day: int, p: SimParams
) -> list[dict[str, Any]]:
    """Each record responds with probability `survey_response`, drawn from a stream keyed by the
    booking's stable origin (never the sequential id)."""
    out: list[dict[str, Any]] = []
    for r in records:
        if not r.origin:  # every booking has a stable origin; never fall back to id
            raise ValueError(f"stay record of booking {r.booking_id} has no origin key")
        # A booking has one stay record but may have a walk record per walked night: each is its
        # own invitation, so a walk record's key adds its reason and day.
        key = r.origin if r.reason == "stay" else (*r.origin, r.reason, r.day)
        rng = stream(seed, "survey", *key)
        if float(rng.random()) >= p.survey_response:
            continue
        noise = rng.standard_normal(4) * _SURVEY_NOISE_SD
        clean = _clip5(r.clean + noise[0])
        cond = _clip5(r.condition + noise[1])
        service = _clip5(r.service + noise[2])
        value = _clip5(r.value + noise[3])
        out.append(
            {
                "day": day,
                "booking_id": r.booking_id,
                "reason": r.reason,
                "clean": clean,
                "condition": cond,
                "service": service,
                "value": value,
                "comment": _comment(clean, cond, service, value),
            }
        )
    return out


def _comment(clean: int, cond: int, service: int, value: int) -> str:
    parts = {"clean": clean, "condition": cond, "service": service}
    worst = min(parts, key=lambda k: (parts[k], k))
    if value < 3:
        return "not worth the price"
    if parts[worst] < _COMMENT_LOW:
        return {
            "clean": "the room was not clean",
            "condition": "the room felt worn and tired",
            "service": "service was slow and unhelpful",
        }[worst]
    return "a pleasant stay"


def mean_los(cfg: ScenarioConfig) -> float:
    """Mean stay length of transient guests, weighted by base-shopper share."""
    total = sum(cfg.base_shoppers[s] for s in SEGMENTS)
    return sum(cfg.base_shoppers[s] * cfg.segment(s).los_mean for s in SEGMENTS) / total


def public_rating(cfg: ScenarioConfig, records: list[StayRecord]) -> float:
    """Display-only Bayesian mean: prior `cfg.public_rating` weighted by `public_prior_months`
    of expected departures, updated by each record's weight x score."""
    p = cfg.params
    departures_per_day = sum(cfg.rooms.values()) * _TYPICAL_OCCUPANCY / mean_los(cfg)
    prior_w = p.public_prior_months * 30 * departures_per_day
    num = prior_w * cfg.public_rating + sum(r.weight * r.score for r in records)
    den = prior_w + sum(r.weight for r in records)
    return num / den


def guest_star_value(cfg: ScenarioConfig) -> float:
    """V: rupees of future margin per guest-star."""
    p = cfg.params
    rack = nominal_rack(cfg)
    avg_rack = sum(rack) / len(rack)
    total = sum(cfg.base_shoppers[s] for s in SEGMENTS)
    leisure_share = cfg.base_shoppers["leisure"] / total
    los = mean_los(cfg)
    dep = 1 / los
    hk_minutes = dep * p.clean_min_departure + (1 - dep) * p.clean_min_stayover
    hk_cost = p.wage_hourly["housekeeping"] * hk_minutes / 60
    commission = cfg.segment("leisure").commission
    margin = avg_rack * (1 - leisure_share * commission) - p.variable_cost - hk_cost
    return p.v_factor * margin * los


def guest_terminal(cfg: ScenarioConfig, records: list[StayRecord]) -> float:
    """Sum of weight x (score - reference score) x V over every stay of the season."""
    q0 = cfg.reference_score
    return sum(r.weight * (r.score - q0) for r in records) * guest_star_value(cfg)
