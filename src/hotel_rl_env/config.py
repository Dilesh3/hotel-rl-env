"""Scenario configuration models (pydantic) and the YAML loader.

Every constant in `SimParams` is a calibrated value (C) or a recorded judgment (J), set from
published Indian hotel, labour and tax figures.
"""

from __future__ import annotations

import datetime
import hashlib
import weakref
from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from hotel_rl_env import scenario_gen

SIM_VERSION = 3  # bump when mechanics change; trajectories of another version are not re-scored
# Bump when agent-visible text changes but the mechanics do not: a trajectory with an older
# text version still replays and scores; the viewer checks its rewards, not its text.
TEXT_VERSION = 8

SEGMENTS: tuple[str, ...] = ("leisure", "corporate")  # transient segments; groups are separate
DEPARTMENTS: tuple[str, ...] = ("housekeeping", "front_desk", "maintenance")
ROOM_TYPES: tuple[str, ...] = ("standard", "premium")
# Value types for the mechanics constants, so a YAML override such as `paid_floor: 75` fails.
Frac = Annotated[float, Field(ge=0, le=1)]  # a share or probability
OpenFrac = Annotated[float, Field(ge=0, lt=1)]  # a share the formulas divide 1 - x by
NonNeg = Annotated[float, Field(ge=0)]
Pos = Annotated[float, Field(gt=0)]
PosInt = Annotated[int, Field(gt=0)]
NonNegInt = Annotated[int, Field(ge=0)]

_SCORE_PARTS: tuple[str, ...] = ("clean", "condition", "service")
_SEVERITIES: tuple[str, ...] = ("mild", "moderate", "severe")
SHIFT_HOURS = 8  # hours in a shift and in a working day
WORKDAYS_PER_MONTH = 26  # the statutory daily-wage divisor (monthly wage / 26; ID Act)


def _keys_equal(name: str, got: Mapping[str, object], want: tuple[str, ...]) -> None:
    if set(got) != set(want):
        raise ValueError(f"{name} keys must be exactly {sorted(want)}, got {sorted(got)}")


class _Config(BaseModel):
    """Shared base: unknown keys are errors, so a YAML typo fails loudly."""

    model_config = ConfigDict(extra="forbid")


def _transient_defaults() -> dict[str, SegmentParams]:
    return {
        "leisure": SegmentParams(
            dow=(0.7, 1.0, 1.0, 1.0, 1.3, 1.3, 0.7),
            lead_mean=17.0,  # India: about half the global lead (Booking.com 2019 survey)
            los_mean=3.0,
            elasticity=1.5,
            premium_pref=0.3,
            cancel_overall=0.38,  # C: India's shorter leads leave less time to cancel
            late_wash=0.03,
            no_show=0.01,
            commission=0.18,  # OTA commission
        ),
        "corporate": SegmentParams(
            dow=(1.15, 1.2, 1.2, 1.15, 0.75, 0.75, 0.6),
            lead_mean=5.0,  # J: the leisure lead-time ratio
            los_mean=2.0,
            elasticity=1.3,
            premium_pref=0.5,
            cancel_overall=0.27,  # C: as for leisure
            late_wash=0.06,
            no_show=0.015,
            commission=0.0,
        ),
    }


class SegmentParams(_Config):
    # frozen: `ScenarioConfig.segment()` caches derived values; change one with model_copy
    model_config = ConfigDict(extra="forbid", frozen=True)

    dow: tuple[float, ...]  # Monday first; multiplies the shopper mean
    lead_mean: float = Field(gt=0)
    lead_max: int = Field(default=90, gt=0)
    los_mean: float = Field(ge=1)  # LOS is geometric on this mean
    elasticity: float = Field(gt=0)  # at market price; sets beta (C, soft-night test)
    premium_pref: float
    cancel_overall: float = Field(ge=0, le=1)  # hazard input, C: tuned to realised rates
    late_wash: float = Field(ge=0, le=1)  # hazard input, C
    no_show: float = Field(ge=0, le=1)
    commission: float = Field(ge=0, le=1)

    @field_validator("dow")
    @classmethod
    def _seven(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        if len(v) != 7 or min(v) <= 0:
            raise ValueError("dow needs 7 positive values, Monday first")
        return v


class RepairTier(_Config):
    """One kind of breakdown repair: its share of breakdowns, the maintenance
    hours it takes and the parts it posts on completion."""

    share: Frac
    hours: Pos
    parts: NonNeg


_INDIA_TIERS = {  # J shares; parts from Urban Company prices
    "minor": RepairTier(share=0.6, hours=1.0, parts=400.0),
    "moderate": RepairTier(share=0.3, hours=3.0, parts=2500.0),
    "major": RepairTier(share=0.1, hours=24.0, parts=12000.0),
}


class SimParams(_Config):
    """Mechanics constants. J marks a judgment, C a value calibrated
    against a band."""

    segments: dict[str, SegmentParams] = Field(default_factory=_transient_defaults)
    # Labour: monthly CTC per FTE in rupees (gross x 1.2: EPF, ESI, bonus,
    # gratuity, meals, uniform); the hourly wage is CTC / (26 x 8), see `wage_hourly`
    salary_monthly: dict[str, Pos] = {
        "housekeeping": 24500.0,
        "front_desk": 27000.0,
        "maintenance": 30000.0,
    }
    clean_min_departure: NonNeg = 35  # J: Indian full-service standard, turndown included
    clean_min_stayover: NonNeg = 25
    fd_floor_shifts: NonNeg = 3
    fd_min_per_arrival: NonNeg = 15  # J: ID check, registration (Form C for foreign guests)
    # Coverage floors: deterministic daily work per room in shifts, beyond the
    # rooms work above: housekeeping public areas and linen room, the bell desk and guest
    # relations, the shift engineer (DG sets, HVAC, water plant). J, raised from 0.04 / 0.025, which
    # gave about 0.17 rooms-division FTE per room against the published 0.28-0.40 for
    # Indian hotels.
    hk_floor_per_room: NonNeg = 0.08
    fd_floor_per_room: NonNeg = 0.04
    maint_floor_per_room: NonNeg = 0.015
    paid_floor: Frac = 1.0  # monthly salaried permanent staff are paid in full
    # contract labour (allowed for a sudden increase in work, Labour Codes 2025) and statutory
    # overtime at twice the ordinary rate (S&E Acts): J blend 1.5x
    premium_rate: Annotated[float, Field(ge=1)] = 1.5
    hire_lead_days: NonNegInt = 15  # J: frontline notice periods of 15-30 days
    # J: frontline cost per hire
    recruit_cost: NonNeg = 10000
    # one month's pay ending a fixed-term contract under its notice clause, not retrenchment
    # (IR Code 2020 s.2(zh)), so no s.70 compensation or s.83 re-skilling fund
    release_days: NonNeg = 26
    quits_annual: dict[str, Frac] = {
        "housekeeping": 0.45,
        "front_desk": 0.40,
        "maintenance": 0.25,
    }
    # Rooms
    variable_cost: NonNeg = 650  # J: amenities, laundry, room energy per occupied room-night
    pm_hours: Pos = 1.5
    pm_overdue_days: PosInt = 90
    # J: the tier of each breakdown is drawn from its own keyed stream; the dict order is the
    # order of the cumulative shares; "major" is also the day-0 backlog's tier
    repair_tiers: dict[str, RepairTier] = Field(default_factory=lambda: dict(_INDIA_TIERS))
    repair_hours_per_day: Pos = 8.0  # J, cap on the hours spent on one room's repair per day
    wear_per_night: Frac = 0.002  # J/C, condition lost per occupied night
    # J/C, daily breakdown hazard at full condition: 1.6 % of rooms out of order on the reference
    # fixture (band 1-3 %), divided by 1.2 for the major tier's three-night outage
    breakdown_base: Frac = 0.0083
    breakdown_slope: NonNeg = 6.0  # J/C, hazard multiplier exp(slope * (1 - condition))
    # Comp set and demand
    comp_noise_sd: NonNeg = 0.08
    comp_noise_ar: OpenFrac = 0.7
    comp_demand_exponent: NonNeg = 0.5  # J: comp rate = base * index ** exponent
    comp_count: PosInt = 6
    outside_share_at_market: Annotated[float, Field(gt=0, lt=1)] = (
        0.5  # J: the comp set's share at market price
    )
    mkt_adstock_decay: OpenFrac = 0.6  # J: daily carry-over of marketing effect (3-day lag)
    # GST on the room tariff: the rate of a night's tariff at or below the
    # threshold and above it. Guests compare tax-inclusive prices; revenue is net of GST. LAW:
    # 5 % / 18 % from 22 Sep 2025 (56th GST Council); 0 / 0 switches it off.
    gst_threshold: NonNeg = 7500.0
    gst_low: Frac = 0.05
    gst_high: Frac = 0.18
    # Overbooking and walks
    overbook_cap_frac: Frac = 0.10
    # J: a walk package (transport, a call, a goodwill amenity) as a share of the comp base, so it
    # scales with the hotel class
    walk_package_frac: NonNeg = 0.40
    walk_weight: NonNeg = 3
    walk_score: float = 1.0
    # Complaints
    complaint_weight: NonNeg = 3
    complaint_score: float = 1.5
    complaint_rate: Frac = 0.02  # J: escalations per departing stay
    # J: the smallest refund that settles a complaint, as a share of the comp base (a fixed
    # refund scaled to the hotel's price level)
    refund_threshold_frac: dict[str, NonNeg] = {"mild": 0.0, "moderate": 0.40, "severe": 1.20}
    # Guest scores
    score_weights: dict[str, NonNeg] = {"clean": 0.4, "condition": 0.3, "service": 0.3}
    clean_score: float = 4.6  # C
    service_score: float = 4.5  # C
    value_slope: NonNeg = 1.0  # C, by the value test
    survey_response: Frac = 0.20
    public_prior_months: PosInt = 24
    v_factor: NonNeg = 0.12
    # Marketing
    mkt_max_lift: NonNeg = 0.8  # J/C: leisure shoppers' lift at saturation
    # J/C: the steady daily spend at which the lift reaches 1 - 1/e of its maximum, as a share
    # of the full-house rooms revenue at the comp base (rooms x comp_base x positioning)
    mkt_scale_frac: Pos = 0.012
    mkt_lag_days: NonNegInt = 3
    # Groups
    group_discount: OpenFrac = 0.13
    group_cutoff_days: NonNegInt = 14
    group_attrition_allow: Frac = 0.20
    group_attrition_damages: Frac = 0.80
    group_max_premium: tuple[NonNeg, NonNeg] = (0.0, 0.25)
    group_pickup: tuple[Pos, Frac] = (0.70, 1.00)
    # Forecast
    forecast_error_sd: NonNeg = 0.15  # J/C

    @model_validator(mode="after")
    def _check(self) -> Self:
        _keys_equal("segments", self.segments, SEGMENTS)
        _keys_equal("salary_monthly", self.salary_monthly, DEPARTMENTS)
        _keys_equal("quits_annual", self.quits_annual, DEPARTMENTS)
        _keys_equal("score_weights", self.score_weights, _SCORE_PARTS)
        _keys_equal("refund_threshold_frac", self.refund_threshold_frac, _SEVERITIES)
        if "major" not in self.repair_tiers:
            raise ValueError('repair_tiers needs a "major" tier (the day-0 backlog uses it)')
        total = sum(t.share for t in self.repair_tiers.values())
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"repair tier shares must sum to 1, got {total}")
        for name in ("group_max_premium", "group_pickup"):
            lo, hi = getattr(self, name)
            if lo > hi:
                raise ValueError(f"{name} must be an ordered pair, got {(lo, hi)}")
        return self

    @property
    def wage_hourly(self) -> dict[str, float]:
        """Rupees per hour by department: monthly CTC / (26 working days x 8 h)."""
        return {k: v / (WORKDAYS_PER_MONTH * SHIFT_HOURS) for k, v in self.salary_monthly.items()}


class Citywide(_Config):
    name: str
    nights: tuple[int, int]
    mult: float = Field(gt=0)


class Shock(_Config):
    name: str
    nights: tuple[int, int]
    mult: float = Field(gt=0)
    market_day: int  # the comp set prices it in from this day
    news_day: int | None = None  # the inbox hears of it (if ever)

    @model_validator(mode="after")
    def _order(self) -> Self:
        if self.market_day > self.nights[0]:
            raise ValueError("market_day must be on or before the shock's first night")
        if self.news_day is not None and self.news_day < self.market_day:
            raise ValueError("news_day must not precede market_day")
        return self


class ContractedGroup(_Config):
    name: str
    nights: dict[int, int]  # night -> rooms
    rate: float = Field(gt=0)
    pickup: float = Field(gt=0, le=1)
    ancillary: float = Field(default=0.0, ge=0)


class ScenarioConfig(_Config):
    name: str
    description: str = ""
    heldout: bool = False
    horizon_days: int = Field(gt=0)
    start_weekday: int = Field(default=0, ge=0, le=6)
    start_date: datetime.date | None = None  # display only; its weekday must be start_weekday
    rooms: dict[str, int]
    # Pricing
    premium_differential: float = Field(gt=0)
    comp_base: float = Field(gt=0)
    positioning: float = Field(default=1.0, gt=0)
    # Demand
    base_shoppers: dict[str, NonNeg]
    season: list[tuple[int, int, float]]
    leisure_los_mean: float | None = None
    citywides: list[Citywide] = []
    shocks: list[Shock] = []
    # Starting state
    start_headcount: dict[str, NonNegInt]
    start_pm_age: tuple[int, int] = (0, 120)
    start_condition: tuple[float, float]
    start_major_repairs: int = Field(default=0, ge=0)
    contracted_groups: list[ContractedGroup] = []
    start_marketing: float = Field(ge=0)
    # Scenario-specific
    quit_shocks: list[tuple[int, str, float]] = []  # (from day, department, quits multiplier)
    fixed_cost_per_day: float = Field(ge=0)
    group_rate_per_week: float = Field(ge=0)
    ancillary_per_room_night: float = Field(default=0.0, ge=0)
    ancillary_margin: float = Field(default=0.30, ge=0, le=1)
    reference_score: Annotated[float, Field(ge=1, le=5)]  # q0, calibrated (the q0 bias test)
    public_rating: Annotated[float, Field(ge=1, le=5)]
    group_kinds: list[str] = []  # text only: the label of each group request
    params: SimParams = SimParams()

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.start_date is not None and self.start_date.weekday() != self.start_weekday:
            raise ValueError(
                f"start_date {self.start_date} is a {self.start_date:%A}, not start_weekday "
                f"{self.start_weekday} (0 = Monday)"
            )
        h = self.horizon_days
        _keys_equal("rooms", self.rooms, ROOM_TYPES)
        _keys_equal("base_shoppers", self.base_shoppers, SEGMENTS)
        _keys_equal("start_headcount", self.start_headcount, DEPARTMENTS)
        if min(self.rooms.values()) <= 0:
            raise ValueError("every room type needs at least one room")
        if sum(self.base_shoppers.values()) <= 0:
            raise ValueError("base_shoppers must have some demand")

        def in_season(label: str, lo: int, hi: int) -> None:
            if not (0 <= lo <= hi <= h - 1):
                raise ValueError(
                    f"{label} nights {lo}..{hi} must satisfy 0 <= start <= end <= {h - 1}"
                )

        for a, b, m in self.season:
            in_season("season", a, b)
            if m <= 0:
                raise ValueError("season multiplier must be positive")
        for c in self.citywides:
            in_season(f"citywide {c.name}", *c.nights)
        for s in self.shocks:
            in_season(f"shock {s.name}", *s.nights)
            if s.market_day < 0 or (s.news_day is not None and s.news_day > s.nights[1]):
                raise ValueError(f"shock {s.name}: market/news day outside the season")
        for g in self.contracted_groups:
            for n, r in g.nights.items():
                in_season(f"group {g.name}", n, n)
                if r <= 0:
                    raise ValueError(f"group {g.name}: rooms must be positive")
        for day, dept, mult in self.quit_shocks:
            if not 0 <= day < h or dept not in DEPARTMENTS or mult <= 0:
                raise ValueError(f"bad quit shock {(day, dept, mult)}")
        lo, hi = self.start_pm_age
        if not 0 <= lo <= hi:
            raise ValueError("start_pm_age must be an ordered pair of days")
        c0, c1 = self.start_condition
        if not 0 <= c0 <= c1 <= 1:
            raise ValueError("start_condition must be an ordered pair within [0, 1]")
        return self

    @property
    def walk_package(self) -> float:
        """Rupees a walk costs beyond the comp rate: transport and a goodwill amenity."""
        return round(self.params.walk_package_frac * self.comp_base, 2)

    @property
    def total_rooms(self) -> int:
        return sum(self.rooms.values())

    def weekday(self, night: int) -> int:
        """Night `night`'s weekday, 0 = Monday."""
        return (self.start_weekday + night) % 7

    def segment(self, name: str) -> SegmentParams:
        """Segment parameters with the scenario's leisure stay length applied."""
        seg = self.params.segments[name]
        if name == "leisure" and self.leisure_los_mean is not None:
            key = (id(seg), self.leisure_los_mean)
            hit = _SEGMENT_COPIES.get(key)
            if hit is not None and hit[0]() is seg:
                return hit[1]
            out = seg.model_copy(update={"los_mean": self.leisure_los_mean})
            drop = lambda _ref, k=key: _SEGMENT_COPIES.pop(k, None)  # noqa: E731
            _SEGMENT_COPIES[key] = (weakref.ref(seg, drop), out)
            return out
        return seg


# segment() is called per shopper; copying the pydantic model each time cost a quarter of a
# season's run time. Keyed on the source object's id; the weak reference drops the entry when the
# source dies (before its id can be reused), so the cache never outlives its configs.
_SEGMENT_COPIES: dict[tuple[int, float], tuple[weakref.ref[SegmentParams], SegmentParams]] = {}


def _scenario_dir() -> Path:
    return Path(str(resources.files("hotel_rl_env") / "scenarios"))


def list_scenarios(include_heldout: bool = False) -> list[str]:
    root = _scenario_dir()
    names = [p.stem for p in root.glob("*.yaml")]
    if include_heldout:
        names += [p.stem for p in (root / "heldout").glob("*.yaml")]
    return sorted(names)


def config_hash(cfg: ScenarioConfig) -> str:
    """Content hash of a config: equal configs hash alike, and any edit changes it."""
    return hashlib.sha256(cfg.model_dump_json().encode()).hexdigest()


def _yaml_file(name_or_path: str) -> Path | None:
    """The YAML file a scenario source names, if any. Only something that looks like a path is
    read from disk, so a stray file in the working directory can never shadow a packaged
    scenario name."""
    path = Path(name_or_path)
    looks_like_path = path.suffix in (".yaml", ".yml") or len(path.parts) > 1
    return path if looks_like_path and path.is_file() else None


def portable_source(name_or_path: str) -> str:
    """The scenario source as it loads from any working directory: a YAML path made absolute;
    a name or a generated name unchanged."""
    if scenario_gen.parse_name(name_or_path) is not None:
        return name_or_path
    path = _yaml_file(name_or_path)
    return name_or_path if path is None else str(path.resolve())


class ScenarioError(ValueError):
    """A scenario file that exists but does not load: its YAML does not parse, or its config
    fails validation."""


# Everything `load_scenario` raises for a scenario it cannot load: an unknown name or missing
# file, a malformed generated name, a file that does not load. Callers that report to a user
# catch exactly these.
SCENARIO_ERRORS = (FileNotFoundError, scenario_gen.ScenarioNameError, ScenarioError)


def load_scenario(name_or_path: str) -> ScenarioConfig:
    """A packaged scenario by name, a YAML file by path, or a generated variant of a public
    scenario by its name `gen:<template>:<seed>` (`scenario_gen`). Raises one of
    `SCENARIO_ERRORS` when it cannot."""
    gen = scenario_gen.parse_name(name_or_path)
    if gen is not None:
        template, seed = gen
        if template not in list_scenarios():  # checked by name: a held-out file is never read
            names = ", ".join(list_scenarios())
            raise FileNotFoundError(
                f"a generated scenario needs a public template, not {template!r} (public "
                f"scenarios: {names})"
            )
        raw = yaml.safe_load((_scenario_dir() / f"{template}.yaml").read_text())
        return ScenarioConfig.model_validate(scenario_gen.generate(raw, template, seed))
    path = _yaml_file(name_or_path)
    if path is None:
        root = _scenario_dir()
        for cand in (root / f"{name_or_path}.yaml", root / "heldout" / f"{name_or_path}.yaml"):
            if cand.is_file():
                path = cand
                break
        else:
            names = ", ".join(list_scenarios())
            raise FileNotFoundError(f"unknown scenario: {name_or_path} (public scenarios: {names})")
    try:
        return ScenarioConfig.model_validate(yaml.safe_load(path.read_text()))
    except (yaml.YAMLError, ValidationError) as e:
        raise ScenarioError(f"scenario {name_or_path} does not load: {e}") from None
