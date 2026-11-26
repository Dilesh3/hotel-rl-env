import pytest

from hotel_rl_env.config import list_scenarios, load_scenario
from hotel_rl_env.sim import guests as g
from hotel_rl_env.sim.state import Booking


def _b(id=1, rate=100.0, origin=("leisure", 5, 0, 3), conditions=(0.9, 0.9)):
    return Booking(
        id=id,
        segment="leisure",
        room_type="standard",
        arrival=5,
        nights=2,
        rates=[rate, rate],
        booked_day=0,
        cancel_day=None,
        no_show=False,
        conditions=list(conditions),
        origin=origin,
    )


def test_value_excluded_from_score():
    cfg = load_scenario("delhi_city_conference")
    half = g.stay_record(_b(rate=50), cfg, 7, 100.0)
    full = g.stay_record(_b(rate=100), cfg, 7, 100.0)
    assert half.score == full.score
    assert half.value > full.value
    assert full.value == pytest.approx(full.score)


def test_score_uses_condition():
    cfg = load_scenario("delhi_city_conference")
    good = g.stay_record(_b(conditions=(1.0, 1.0)), cfg, 7, 100.0)
    bad = g.stay_record(_b(conditions=(0.5, 0.5)), cfg, 7, 100.0)
    assert good.condition == 5.0 and bad.condition == 3.0
    assert good.score > bad.score


def test_walk_and_complaint_weights():
    cfg = load_scenario("delhi_city_conference")
    w = g.walk_record(_b(), 7, cfg.params)
    assert w.weight == 3 and w.score == 1.0 and w.reason == "walk"
    c = g.complaint_override(g.stay_record(_b(), cfg, 7, 100.0), cfg.params)
    assert c.weight == cfg.params.complaint_weight
    assert c.score == cfg.params.complaint_score and c.reason == "complaint"


def test_guest_terminal_zero_at_reference():
    cfg = load_scenario("delhi_city_conference")
    recs = [g.stay_record(_b(id=i), cfg, 7, 100.0) for i in range(5)]
    for r in recs:
        r.score = cfg.reference_score
    assert g.guest_terminal(cfg, recs) == pytest.approx(0.0)
    recs[0].score = cfg.reference_score - 1
    assert g.guest_terminal(cfg, recs) == pytest.approx(-g.guest_star_value(cfg))


@pytest.mark.parametrize("name", list_scenarios())
def test_guest_star_value_in_spec_range(name):
    """V / comp base in [0.15, 0.50]."""
    cfg = load_scenario(name)
    assert 0.15 <= g.guest_star_value(cfg) / cfg.comp_base <= 0.50


def test_public_rating_moves_little():
    for n in list_scenarios():
        cfg = load_scenario(n)
        base = g.stay_record(_b(), cfg, 7, 100.0)
        n_stays = int(sum(cfg.rooms.values()) * 0.75 * cfg.horizon_days / g.mean_los(cfg))
        recs = [base] * n_stays
        worse = [type(base)(**{**base.__dict__, "score": base.score - 1})] * n_stays
        assert abs(g.public_rating(cfg, worse) - g.public_rating(cfg, recs)) < 0.2
        assert g.public_rating(cfg, []) == cfg.public_rating


def test_survey_keyed_by_origin_not_id():
    cfg = load_scenario("delhi_city_conference")
    a = g.stay_record(_b(id=1), cfg, 7, 100.0)
    b = g.stay_record(_b(id=999), cfg, 7, 100.0)
    for seed in range(40):
        assert g.survey_responses([a], seed, 7, cfg.params) == [
            {**r, "booking_id": 1} for r in g.survey_responses([b], seed, 7, cfg.params)
        ]


def test_survey_rate_and_value_comment():
    cfg = load_scenario("delhi_city_conference")
    recs = [
        g.stay_record(_b(id=i, origin=("leisure", 5, 0, i)), cfg, 7, 100.0) for i in range(2000)
    ]
    out = g.survey_responses(recs, 0, 7, cfg.params)
    assert 0.16 < len(out) / 2000 < 0.24
    assert all(1 <= r["clean"] <= 5 for r in out)
    assert not any(r["comment"] == "not worth the price" for r in out if r["value"] >= 3)
    pricey = [
        g.stay_record(_b(id=i, rate=300, origin=("leisure", 5, 0, i)), cfg, 7, 100.0)
        for i in range(500)
    ]
    assert any(
        r["comment"] == "not worth the price" for r in g.survey_responses(pricey, 0, 7, cfg.params)
    )


def test_survey_draws_differ_between_records_of_one_booking():
    """A walked multi-night guest has a walk record per walked night and a stay record; each is
    its own survey invitation, so the respond draws must not be one shared draw."""
    from hotel_rl_env.config import SimParams
    from hotel_rl_env.sim.guests import survey_responses
    from hotel_rl_env.sim.state import StayRecord

    p = SimParams(survey_response=0.5)

    def rec(i: int, reason: str, day: int) -> StayRecord:
        return StayRecord(i, day, 1.0, 4.0, 4.0, 4.0, 4.0, 4.0, reason, ("leisure", 5, 1, i))

    walk = {
        r["booking_id"] for r in survey_responses([rec(i, "walk", 5) for i in range(400)], 0, 5, p)
    }
    stay = {
        r["booking_id"] for r in survey_responses([rec(i, "stay", 8) for i in range(400)], 0, 8, p)
    }
    assert walk != stay  # identical sets mean one shared draw per booking
    assert 0.15 < len(walk & stay) / 400 < 0.35  # independent: about 0.5 x 0.5
