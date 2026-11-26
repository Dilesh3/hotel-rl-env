import copy
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from hotel_rl_env.config import (
    DEPARTMENTS,
    ROOM_TYPES,
    SEGMENTS,
    SIM_VERSION,
    ScenarioConfig,
    SimParams,
    _scenario_dir,
    list_scenarios,
    load_scenario,
)


def _boutique_dict() -> dict:
    return yaml.safe_load((_scenario_dir() / "goa_boutique_offseason.yaml").read_text())


def test_public_scenarios():
    assert list_scenarios() == [
        "delhi_city_conference",
        "goa_boutique_offseason",
        "nagpur_aging_property",
        "udaipur_resort_peak",
    ]


def test_constants():
    assert SIM_VERSION == 3
    assert SEGMENTS == ("leisure", "corporate")
    assert ROOM_TYPES == ("standard", "premium")
    assert set(DEPARTMENTS) == {"housekeeping", "front_desk", "maintenance"}


def test_segment_defaults_match_spec():
    p = SimParams()
    assert p.segments["leisure"].commission == 0.18 and p.segments["corporate"].commission == 0.0
    assert p.segments["leisure"].lead_mean == 17 and p.segments["corporate"].lead_mean == 5
    assert (p.segments["leisure"].no_show, p.segments["corporate"].no_show) == (0.01, 0.015)
    assert p.premium_rate == 1.5 and p.paid_floor == 1.0 and p.overbook_cap_frac == 0.10
    for seg in p.segments.values():
        assert len(seg.dow) == 7 and 0.9 < sum(seg.dow) / 7 < 1.1
        assert 1.3 <= seg.elasticity <= 1.8 and seg.lead_max == 90


@pytest.mark.parametrize(
    "bad",
    [
        {"rooms": {"standard": 30}},  # missing premium
        {
            "shocks": [
                {"name": "x", "nights": [5, 3], "mult": 1.5, "market_day": 1, "news_day": None}
            ]
        },
        {
            "shocks": [
                {"name": "x", "nights": [10, 12], "mult": 1.5, "market_day": 11, "news_day": None}
            ]
        },  # market day after start
        {"citywides": [{"name": "c", "nights": [40, 50], "mult": 2.0}]},  # outside a 45-day season
        {"start_headcount": {"housekeeping": 3}},  # missing departments
        {"base_shoppers": {"leisure": 5.0}},  # missing segment
        {"season": [[0, 45, 1.0]]},  # past the horizon
        {"quit_shocks": [[5, "chef", 2.0]]},  # unknown department
        {"unknown_key": 1},
        {"start_date": "2026-10-26", "start_weekday": 1},  # 26 Oct 2026 is a Monday
    ],
)
def test_invalid_scenarios_fail_at_load(bad):
    data = copy.deepcopy(_boutique_dict())
    data.update(bad)
    with pytest.raises(ValidationError):
        ScenarioConfig.model_validate(data)


@pytest.mark.parametrize(
    "bad",
    [
        {"paid_floor": 75},  # a percent typed for a fraction
        {"paid_floor": -0.1},
        {"premium_rate": 0.9},  # premium below straight time
        {"survey_response": 1.2},
        {"overbook_cap_frac": -0.1},
        {"outside_share_at_market": 1.0},  # the choice model divides by 1 - S
        {"mkt_adstock_decay": 1.0},
        {"mkt_scale_frac": 0.0},  # the marketing curve divides by it
        {"comp_noise_ar": 1.0},
        {"complaint_rate": 1.5},
        {"group_attrition_damages": 2.0},
        {"group_pickup": [0.9, 0.7]},  # unordered range
        {"group_pickup": [0.0, 1.0]},  # zero pickup
        {"group_max_premium": [0.2, 0.1]},
        {"pm_hours": 0},
        {"pm_overdue_days": 0},
        {"comp_count": 0},
        {"hire_lead_days": -1},
        {"recruit_cost": -5},
        {"salary_monthly": {"housekeeping": 0, "front_desk": 27000, "maintenance": 30000}},
        {"quits_annual": {"housekeeping": 1.5, "front_desk": 0.6, "maintenance": 0.3}},
        {"score_weights": {"clean": -0.4, "condition": 0.7, "service": 0.7}},
        {"forecast_error_sd": -0.1},
    ],
)
def test_out_of_range_params_fail_at_load(bad):
    with pytest.raises(ValidationError):
        SimParams.model_validate(bad)


@pytest.mark.parametrize(
    "bad",
    [
        {"start_headcount": {"housekeeping": -1, "front_desk": 3, "maintenance": 1}},
        {"base_shoppers": {"leisure": -1.0, "corporate": 2.0}},
        {"base_shoppers": {"leisure": 0.0, "corporate": 0.0}},  # no demand: divides by zero
        {"public_rating": 9.0},
        {"reference_score": 0.5},
        {"start_pm_age": [10, 5]},
    ],
)
def test_out_of_range_scenario_values_fail_at_load(bad):
    data = copy.deepcopy(_boutique_dict())
    data.update(bad)
    with pytest.raises(ValidationError):
        ScenarioConfig.model_validate(data)


def test_every_shipped_scenario_still_loads():
    for name in list_scenarios(include_heldout=True):
        load_scenario(name)


def test_unknown_scenario_name_fails_with_the_list():
    """A scenario name without its city fails, and the message
    lists the public names."""
    with pytest.raises(FileNotFoundError) as e:
        load_scenario("city_conference")
    msg = str(e.value)
    assert "delhi_city_conference" in msg and "goa_boutique_offseason" in msg
    assert "heldout" not in msg  # the held-out names are not advertised


def test_unknown_param_rejected():
    with pytest.raises(ValidationError):
        SimParams.model_validate({"nonsense": 1})


def test_india_labour_and_tax_defaults():
    """Indian labour, tax and recruiting defaults."""
    p = SimParams()
    assert p.salary_monthly == {"housekeeping": 24500, "front_desk": 27000, "maintenance": 30000}
    assert p.wage_hourly["housekeeping"] == pytest.approx(24500 / (26 * 8))
    assert (p.release_days, p.hire_lead_days, p.recruit_cost) == (26, 15, 10000)
    assert p.quits_annual == {"housekeeping": 0.45, "front_desk": 0.40, "maintenance": 0.25}
    assert (p.clean_min_departure, p.clean_min_stayover, p.fd_min_per_arrival) == (35, 25, 15)
    assert (p.gst_threshold, p.gst_low, p.gst_high) == (7500, 0.05, 0.18)
    assert (p.variable_cost, p.walk_package_frac) == (650, 0.40)
    assert p.refund_threshold_frac == {"mild": 0.0, "moderate": 0.40, "severe": 1.20}


def test_walk_package_scales_with_the_comp_base():
    """A walk costs the comp rate plus a package (transport and a goodwill
    amenity) of 0.40 x the comp base."""
    assert load_scenario("goa_boutique_offseason").walk_package == 2000
    assert load_scenario("udaipur_resort_peak").walk_package == 6400


def test_scenario_horizons():
    assert {n: load_scenario(n).horizon_days for n in list_scenarios()} == {
        "nagpur_aging_property": 45,
        "goa_boutique_offseason": 45,
        "delhi_city_conference": 45,
        "udaipur_resort_peak": 60,
    }


def test_scenario_shapes():
    sizes = {n: load_scenario(n).total_rooms for n in list_scenarios()}
    assert sizes == {
        "nagpur_aging_property": 80,
        "goa_boutique_offseason": 40,
        "delhi_city_conference": 120,
        "udaipur_resort_peak": 100,
    }
    aging = load_scenario("nagpur_aging_property")
    assert aging.start_major_repairs > 0 and aging.quit_shocks
    city = load_scenario("delhi_city_conference")
    assert [c.mult > 1 for c in city.citywides] == [False, True]  # Diwali week, the trade fair
    assert len(city.shocks) == 1
    assert city.shocks[0].news_day is not None
    assert all(not load_scenario(n).heldout for n in list_scenarios())


def test_leisure_los_override():
    resort = load_scenario("udaipur_resort_peak")
    assert resort.segment("leisure").los_mean == 4.1
    assert resort.segment("corporate").los_mean == 2.0


def test_start_date_and_group_kinds_load() -> None:
    data = copy.deepcopy(_boutique_dict())
    data.update({"start_date": "2026-10-26", "start_weekday": 0, "group_kinds": ["wedding party"]})
    cfg = ScenarioConfig.model_validate(data)
    assert str(cfg.start_date) == "2026-10-26" and cfg.group_kinds == ["wedding party"]
    undated = {k: v for k, v in _boutique_dict().items() if k != "start_date"}
    assert ScenarioConfig.model_validate(undated).start_date is None


def test_segment_copies_do_not_outlive_their_config() -> None:
    """`segment()` caches the leisure copy only while its config lives: building many envs (each
    deep-copies its config) must not grow any module-level cache."""
    import gc
    import sys

    import hotel_rl_env.config as config_module

    base = load_scenario("udaipur_resort_peak")  # has a leisure stay length override
    module_dicts = [v for v in vars(config_module).values() if isinstance(v, dict)]
    before = [len(d) for d in module_dicts]

    def build() -> None:
        cfg = base.model_copy(deep=True)
        seg = cfg.segment("leisure")
        assert seg.los_mean == cfg.leisure_los_mean
        assert cfg.segment("leisure") is seg  # cached while the config lives

    for _ in range(200):
        build()
    gc.collect()
    assert [len(d) for d in module_dicts] == before
    assert sys.getrefcount(base) < 10


def test_portable_source_makes_only_yaml_paths_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A YAML path becomes absolute (it then loads from any directory); a name, a generated name
    and a stray file named like a scenario stay as given, as `load_scenario` reads them."""
    from hotel_rl_env.config import portable_source

    (tmp_path / "x.yaml").write_text("")
    (tmp_path / "goa_boutique_offseason").write_text("")
    monkeypatch.chdir(tmp_path)
    assert portable_source("x.yaml") == str((tmp_path / "x.yaml").resolve())
    assert portable_source("goa_boutique_offseason") == "goa_boutique_offseason"
    assert portable_source("gen:goa_boutique_offseason:3") == "gen:goa_boutique_offseason:3"
    assert portable_source("missing.yaml") == "missing.yaml"


def test_public_prior_months_must_be_positive() -> None:
    """0 months of prior reviews divided by zero in the public rating."""
    with pytest.raises(ValidationError):
        SimParams(public_prior_months=0)


def test_segment_params_are_frozen() -> None:
    """`ScenarioConfig.segment()` caches derived parameters, so an in-place edit would go stale;
    a segment is changed with `model_copy(update=...)` instead."""
    cfg = load_scenario("goa_boutique_offseason")
    with pytest.raises(ValidationError):
        cfg.params.segments["leisure"].elasticity = 2.0
