"""Generated training scenarios: `gen:<template>:<seed>` variants of a public scenario."""

from __future__ import annotations

from pathlib import Path

import pytest

from hotel_rl_env import play, scenario_gen
from hotel_rl_env.config import list_scenarios, load_scenario
from hotel_rl_env.env import HotelEnv

PUBLIC = list_scenarios()
VARIANT_SEEDS = range(50)


def _clip(a: int, b: int, h: int) -> tuple[int, int]:
    return max(a, 0), min(b, h - 1)


def test_a_generated_name_loads_deterministically() -> None:
    name = "gen:delhi_city_conference:7"
    a, b = load_scenario(name), load_scenario(name)
    assert a == b and a.name == name and not a.heldout
    assert scenario_gen.parse_name(name) == ("delhi_city_conference", 7)
    assert scenario_gen.parse_name("delhi_city_conference") is None


def test_seeds_give_different_variants() -> None:
    cfgs = [load_scenario(f"gen:goa_boutique_offseason:{s}") for s in range(12)]
    assert len({c.start_date for c in cfgs}) > 4
    assert len({c.comp_base for c in cfgs}) > 8
    assert len({tuple(s.nights for s in c.shocks) for c in cfgs}) > 4


@pytest.mark.parametrize("template", PUBLIC)
def test_every_variant_validates_and_moves_with_the_calendar(template: str) -> None:
    base = load_scenario(template)
    h = base.horizon_days
    assert base.start_date is not None
    for seed in VARIANT_SEEDS:
        cfg = load_scenario(f"gen:{template}:{seed}")  # ScenarioConfig validates it
        assert cfg.start_date is not None
        k = (cfg.start_date - base.start_date).days
        assert abs(k) <= scenario_gen.WINDOW_SHIFT
        assert cfg.start_weekday == (base.start_weekday + k) % 7
        assert (cfg.horizon_days, cfg.rooms, cfg.params) == (h, base.rooms, base.params)
        assert (cfg.reference_score, cfg.leisure_los_mean) == (
            base.reference_score,
            base.leisure_los_mean,
        )
        # the calendar slides under the season: season, citywides, contracted nights, quits
        covered = sorted(n for a, b, _ in cfg.season for n in range(a, b + 1))
        assert covered == list(range(h))
        for c in cfg.citywides:
            src = next(x for x in base.citywides if x.name == c.name)
            assert c.nights == _clip(src.nights[0] - k, src.nights[1] - k, h)
        for g in cfg.contracted_groups:
            src = next(x for x in base.contracted_groups if x.name == g.name)
            assert g.nights == {n - k: r for n, r in src.nights.items() if 0 <= n - k < h}
        assert [q[0] for q in cfg.quit_shocks] == [
            min(max(q[0] - k, 0), h - 1) for q in base.quit_shocks
        ]
        # the price level moves every rupee level of the market together
        level = cfg.comp_base / base.comp_base
        lo, hi = scenario_gen.PRICE_LEVEL
        assert lo - 0.01 <= level <= hi + 0.01
        assert cfg.fixed_cost_per_day / base.fixed_cost_per_day == pytest.approx(level, rel=0.01)
        for d, n in cfg.start_headcount.items():
            assert n >= 1 and abs(n - base.start_headcount[d]) <= 1


@pytest.mark.parametrize("template", ["delhi_city_conference", "goa_boutique_offseason"])
def test_template_shocks_are_redrawn_with_their_shape(template: str) -> None:
    base = {s.name: s for s in load_scenario(template).shocks}
    firsts = set()
    for seed in VARIANT_SEEDS:
        cfg = load_scenario(f"gen:{template}:{seed}")
        for s in cfg.shocks:
            src = base.get(s.name)
            if src is None:  # an extra shock (tested below)
                continue
            firsts.add(s.nights[0])
            assert s.nights[1] - s.nights[0] == src.nights[1] - src.nights[0]
            assert s.nights[0] - s.market_day == src.nights[0] - src.market_day
            assert src.news_day is not None and s.news_day is not None
            assert s.nights[0] - s.news_day == src.nights[0] - src.news_day
            lo, hi = sorted((src.mult**0.8, src.mult**1.25))
            assert lo - 1e-9 <= s.mult <= hi + 1e-9
    assert len(firsts) > 10  # the timing is not learnable from the template


def test_some_variants_get_an_extra_hidden_shock() -> None:
    names = {s[0] for s in scenario_gen.EXTRA_SHOCKS}
    counts = []
    for seed in VARIANT_SEEDS:
        cfg = load_scenario(f"gen:nagpur_aging_property:{seed}")  # no shock of its own
        extra = [s for s in cfg.shocks if s.name in names]
        counts.append(len(extra))
        for s in extra:
            assert 2 <= s.nights[1] - s.nights[0] + 1 <= 4 and s.market_day < s.nights[0]
    assert 10 < sum(counts) < 40 and set(counts) == {0, 1}


def test_heldout_and_unknown_templates_are_refused() -> None:
    heldout = [n for n in list_scenarios(include_heldout=True) if n not in PUBLIC]
    for name in [*heldout, "nope"]:
        with pytest.raises(FileNotFoundError, match="public"):
            load_scenario(f"gen:{name}:0")


@pytest.mark.parametrize(
    "name",
    [
        "gen:delhi_city_conference",
        "gen:delhi_city_conference:x",
        "gen:delhi_city_conference:-1",
        "gen:delhi_city_conference:1:2",
        "gen::3",
        "gen:delhi_city_conference:²",
    ],
)
def test_malformed_names_raise(name: str) -> None:
    with pytest.raises(ValueError, match="gen:<template>:<seed>"):
        load_scenario(name)


def test_env_play_and_baselines_accept_a_generated_name(tmp_path: Path) -> None:
    from hotel_rl_env.scoring import baseline_results

    name = "gen:goa_boutique_offseason:3"
    env = HotelEnv(name)
    env.reset(0)
    assert env.cfg.name == name
    assert set(baseline_results(name, 0)) == {"do_nothing", "heuristic", "oracle"}
    play.cmd_new(tmp_path / "s", name, 0, "gen")
    assert play.cmd_step(tmp_path / "s", '{"tool": "end_day"}') == 0
