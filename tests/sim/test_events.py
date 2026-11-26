import copy

import pytest

from hotel_rl_env.config import load_scenario
from hotel_rl_env.rng import stream
from hotel_rl_env.sim import events as ev
from hotel_rl_env.sim import reservations as rv
from hotel_rl_env.sim.checks import DecisionError
from hotel_rl_env.sim.events import EVENT_SPECS, respond
from hotel_rl_env.sim.guests import stay_record, walk_record
from hotel_rl_env.sim.market import rack_ladder
from hotel_rl_env.sim.state import Booking, Event, GroupBlock, new_state


def _setup(name="delhi_city_conference", seed=0):
    cfg = load_scenario(name)
    st = new_state(cfg, seed, rack_ladder(cfg, seed))
    for r in st.rooms:
        r.status = "in_service"
    return cfg, st


def _group_event(st, offered=100.0, max_rate=110.0, pickup=0.8, first=30, rooms=10, nights=2):
    e = Event(
        id="E1",
        type="group_request",
        created_day=0,
        deadline_day=3,
        text="",
        options=["accept", "decline", "counter"],
        default_option="decline",
        params={
            "nights": {first + i: rooms for i in range(nights)},
            "rooms": rooms,
            "block_id": "G0-0",
            "offered": offered,
            "ancillary": 20.0,
            "cutoff_day": first - 14,
        },
        hidden={"max_rate": max_rate, "pickup": pickup},
    )
    st.events.append(e)
    return e


def _complaint(cfg, st, severity="moderate", value=30000.0):
    b = Booking(
        id=st.next_booking_id,
        segment="leisure",
        room_type="standard",
        arrival=3,
        nights=3,
        rates=[value / 3] * 3,
        booked_day=0,
        cancel_day=None,
        no_show=False,
        origin=("leisure", 3, 0, 1),
    )
    st.next_booking_id += 1
    b.status = "departed"
    st.bookings.append(b)
    st.stays.append(stay_record(b, cfg, 6, 100.0))
    e = Event(
        id="E2",
        type="complaint",
        created_day=6,
        deadline_day=8,
        text="",
        options=["apologize", "refund", "ignore"],
        default_option="ignore",
        params={"booking_id": b.id, "stay_value": value},
        hidden={"severity": severity},
    )
    st.events.append(e)
    return b, e


def test_event_specs_match_config():
    assert tuple(EVENT_SPECS) == ("group_request", "complaint", "market_news")


def test_counter_accepted_iff_at_or_below_hidden_max():
    cfg, st = _setup()
    e = _group_event(st, max_rate=110.0)
    respond(st, cfg, e, "counter", 110.0)
    assert e.status == "accepted" and st.groups[0].rate == 110.0
    cfg, st = _setup()
    e = _group_event(st, max_rate=110.0)
    respond(st, cfg, e, "counter", 110.01)
    assert e.status == "lost" and not st.groups


def test_one_counter_only_and_lost_on_fail():
    cfg, st = _setup()
    e = _group_event(st, max_rate=105.0)
    respond(st, cfg, e, "counter", 120.0)
    assert e.status == "lost"
    with pytest.raises(DecisionError):
        respond(st, cfg, e, "counter", 101.0)
    with pytest.raises(DecisionError):
        respond(st, cfg, e, "accept")


def test_attrition_fee_regardless_of_resale():
    cfg, st = _setup()
    e = _group_event(st, offered=100.0, pickup=0.6, first=30, rooms=20, nights=2)
    respond(st, cfg, e, "accept")
    blk = st.groups[0]
    assert blk.picked is None
    assert ev.group_cutoffs(st, cfg, blk.cutoff_day - 1) == 0
    st.day = blk.cutoff_day
    fee = ev.group_cutoffs(st, cfg, blk.cutoff_day)
    assert fee == pytest.approx(0.8 * 100.0 * 4 * 2)  # shortfall 8, allowance 4, two nights
    assert st.today_ledger().lines["attrition_fees"] == pytest.approx(fee)
    assert blk.picked == {30: 12, 31: 12}
    assert ev.group_cutoffs(st, cfg, blk.cutoff_day) == 0  # cut once
    assert rv.block_rooms(st, 30) == 0 and rv.booked_count(st, "standard", 30) == 12
    gb = [b for b in st.bookings if b.segment == "group"]
    assert len(gb) == 12 and all(b.nights == 2 and b.rates == [100.0, 100.0] for b in gb)
    assert all(b.cancel_day is None and not b.no_show for b in gb)
    assert len({b.origin for b in gb}) == 12


def test_group_decomposition_into_runs():
    cfg, st = _setup()
    blk = GroupBlock("G", {30: 3, 31: 2, 32: 3}, 90.0, 0.0, cutoff_day=0, pickup_frac=1.0)
    ev.add_block(st, cfg, blk, 0)
    spans = sorted((b.arrival, b.nights) for b in st.bookings)
    assert spans == [(30, 1), (30, 3), (30, 3), (32, 1)]
    assert sum(b.nights for b in st.bookings) == 8  # 3+2+3 room-nights
    assert rv.booked_count(st, "standard", 31) == 2 and rv.booked_count(st, "standard", 32) == 3


def test_accept_inside_cutoff_applies_pickup_at_once():
    cfg, st = _setup()
    e = _group_event(st, pickup=0.5, first=10, rooms=10, nights=1)  # cutoff_day -4 <= day 0
    respond(st, cfg, e, "accept")
    assert st.groups[0].picked == {10: 5}
    assert sum(1 for b in st.bookings if b.segment == "group") == 5
    assert ev.group_cutoffs(st, cfg, -4) == 0  # not cut twice


def test_contracted_blocks_known_pickup():
    cfg = load_scenario("delhi_city_conference")
    blocks = ev.contracted_blocks(cfg)
    assert len(blocks) == len(cfg.contracted_groups)
    for b, g in zip(blocks, cfg.contracted_groups, strict=True):
        assert b.contracted and b.pickup_frac == g.pickup and b.rate == g.rate


def test_apology_resolves_only_mild():
    cfg, st = _setup()
    _, e = _complaint(cfg, st, "mild")
    respond(st, cfg, e, "apologize")
    assert e.status == "resolved"
    _, e = _complaint(cfg, st, "moderate")
    respond(st, cfg, e, "apologize")
    assert e.status == "unresolved"


def test_refund_threshold_and_ledger():
    cfg, st = _setup()
    thr = ev.refund_threshold(cfg, "moderate")
    b, e = _complaint(cfg, st, "moderate")
    respond(st, cfg, e, "refund", thr)
    assert e.status == "resolved" and st.today_ledger().lines["refunds"] == thr
    assert st.stays[0].reason == "stay"
    b, e = _complaint(cfg, st, "moderate")
    respond(st, cfg, e, "refund", thr - 1)
    assert e.status == "unresolved" and st.stays[-1].reason == "complaint"


def test_unresolved_complaint_replaces_stay_record_weight_3_score_1_5():
    cfg, st = _setup()
    b, e = _complaint(cfg, st, "severe")
    respond(st, cfg, e, "ignore")
    r = st.stays[0]
    assert (r.weight, r.score, r.reason, r.booking_id) == (3, 1.5, "complaint", b.id)
    # expiry applies the default (ignore); the final day expires everything
    b2, e2 = _complaint(cfg, st, "mild")
    ev.expire_events(st, cfg, 7, False)
    assert e2.status == "open"
    ev.expire_events(st, cfg, 8, False)
    assert e2.status == "expired" and st.stays[-1].reason == "complaint"


def test_expire_final_closes_everything_with_defaults():
    cfg, st = _setup()
    g = _group_event(st)
    ev.expire_events(st, cfg, 0, True)
    assert g.status == "expired" and g.chosen == "decline" and not st.groups


def test_invalid_response_no_side_effect():
    cfg, st = _setup()
    g = _group_event(st, offered=100.0)
    _, c = _complaint(cfg, st, "moderate", value=300.0)
    before = copy.deepcopy(st)
    for e, opt, amt in [
        (g, "counter", 100.0),
        (g, "counter", None),
        (g, "counter", "x"),
        (g, "bogus", None),
        (c, "refund", 301.0),
        (c, "refund", 0),
        (c, "refund", None),
        (c, "bogus", None),
    ]:
        with pytest.raises(DecisionError):
            respond(st, cfg, e, opt, amt)
        assert st == before


def test_accept_without_capacity_is_an_error_without_side_effect():
    cfg, st = _setup()
    e = _group_event(st, rooms=cfg.rooms["standard"] + 50)
    before = copy.deepcopy(st)
    for opt, amt in [("accept", None), ("counter", 120.0)]:
        with pytest.raises(DecisionError):
            respond(st, cfg, e, opt, amt)
        assert st == before


def test_group_blocks_need_physical_rooms_not_the_overbooking_allowance():
    """A group block is contracted inventory, so acceptance needs rooms in
    service; the overbooking limit is a transient instrument and never makes room for a block."""
    cfg, st = _setup()
    e = _group_event(st, rooms=cfg.rooms["standard"] + 2)  # 2 more than the standard rooms
    for n in e.params["nights"]:
        st.overbook[n] = 5  # an allowance that would cover the excess
    before = copy.deepcopy(st)
    with pytest.raises(DecisionError):
        respond(st, cfg, e, "accept", None)
    assert st == before


def test_generate_groups_respect_rules_and_are_deterministic():
    cfg = load_scenario("delhi_city_conference").model_copy(update={"group_rate_per_week": 70.0})
    _, st = _setup()
    out = []
    for d in range(10):
        out += ev.generate_events(st, cfg, 3, d)
    groups = [e for e in out if e.type == "group_request"]
    assert len(groups) > 20
    for e in groups:
        ns = e.params["nights"]
        assert max(ns) <= cfg.horizon_days - 1
        assert e.created_day + 7 <= min(ns) <= e.created_day + 40
        assert e.params["offered"] <= e.hidden["max_rate"] <= e.params["offered"] * 1.25 + 1e-9
        assert 0.7 <= e.hidden["pickup"] <= 1.0
        assert e.options == ["accept", "decline", "counter"] and e.deadline_day == e.created_day + 3
    _, st2 = _setup()
    again = []
    for d in range(10):
        again += ev.generate_events(st2, cfg, 3, d)
    assert [(e.id, e.text, e.hidden) for e in again] == [(e.id, e.text, e.hidden) for e in out]


def test_no_group_request_that_runs_past_the_season():
    cfg = load_scenario("delhi_city_conference").model_copy(update={"group_rate_per_week": 700.0})
    _, st = _setup()
    late = cfg.horizon_days - 8  # lead >= 7 leaves at most one night before the end
    for d in range(late, cfg.horizon_days):
        for e in ev.generate_events(st, cfg, 1, d):
            assert max(e.params["nights"]) <= cfg.horizon_days - 1


def test_complaints_from_departures_keyed_by_origin():
    base = load_scenario("delhi_city_conference")
    cfg = base.model_copy(
        update={
            "params": base.params.model_copy(update={"complaint_rate": 0.5}),
            "group_rate_per_week": 0.0,
        }
    )
    _, st = _setup()
    ids = []
    for i in range(200):
        b = Booking(
            id=1000 + i, segment="leisure", room_type="standard", arrival=1, nights=2,
            rates=[100.0, 100.0], booked_day=0, cancel_day=None, no_show=False,
            origin=("leisure", 1, 0, i),
        )  # fmt: skip
        b.status = "departed"
        st.bookings.append(b)
        ids.append(b.id)
    out = ev.generate_events(st, cfg, 5, 3, ids)
    cs = [e for e in out if e.type == "complaint"]
    assert 70 < len(cs) < 130
    assert {e.hidden["severity"] for e in cs} == {"mild", "moderate", "severe"}
    assert all(e.params["stay_value"] == 200.0 and e.deadline_day == 5 for e in cs)
    # booking ids do not matter, origins do
    for b in st.bookings:
        b.id += 5000
    _, st_b = _setup()
    st_b.bookings = st.bookings
    again = ev.generate_events(st_b, cfg, 5, 3, [b.id for b in st.bookings])
    assert [e.hidden for e in again if e.type == "complaint"] == [e.hidden for e in cs]
    assert not ev.generate_events(st_b, cfg, 5, 4, [])  # nobody departed, no complaints


def test_tone_correlates_with_severity():
    hits = {s: [0, 0] for s in ev.SEVERITIES}
    for i in range(3000):
        s = ev.SEVERITIES[i % 3]
        u = [float(x) for x in stream(1, "tone", i).random(3)]
        cue = ev._tone(s, u)
        hits[s][0] += cue in ev._CUES[s]
        hits[s][1] += 1
    for s in ev.SEVERITIES:
        assert 0.6 < hits[s][0] / hits[s][1] < 0.85


def test_market_news_on_news_day():
    cfg, st = _setup()
    shocks = [s for s in cfg.shocks if s.news_day is not None]
    assert shocks
    s = shocks[0]
    news_day = s.news_day
    assert news_day is not None
    assert not [e for e in ev.generate_events(st, cfg, 0, news_day - 1) if e.type == "market_news"]
    news = [e for e in ev.generate_events(st, cfg, 0, news_day) if e.type == "market_news"]
    assert len(news) == 1 and news[0].options == [] and s.name in news[0].text


def test_complaint_replaces_only_the_stay_record_not_the_walk_record():
    cfg, st = _setup()
    b, e = _complaint(cfg, st, "severe")
    b.walked_nights.append(3)
    st.stays.insert(0, walk_record(b, 3, cfg.params))
    respond(st, cfg, e, "ignore")
    assert [r.reason for r in st.stays] == ["walk", "complaint"]
    assert st.stays[0].score == cfg.params.walk_score


def test_missing_stay_record_is_an_error():
    cfg, st = _setup()
    _, e = _complaint(cfg, st, "severe")
    st.stays.clear()
    with pytest.raises(AssertionError, match="exactly one stay record"):
        ev.expire_events(st, cfg, 99, True)


def test_stay_value_excludes_walked_nights():
    base = load_scenario("delhi_city_conference")
    cfg = base.model_copy(update={"params": base.params.model_copy(update={"complaint_rate": 1.0})})
    _, st = _setup()
    b = Booking(
        id=1, segment="leisure", room_type="standard", arrival=1, nights=3,
        rates=[100.0, 110.0, 120.0], booked_day=0, cancel_day=None, no_show=False,
        origin=("leisure", 1, 0, 0), walked_nights=[2],
    )  # fmt: skip
    st.bookings.append(b)
    (c,) = [e for e in ev.generate_events(st, cfg, 0, 4, [1]) if e.type == "complaint"]
    assert c.params["stay_value"] == 220.0


def test_group_block_ids_do_not_depend_on_event_counter():
    cfg = load_scenario("delhi_city_conference").model_copy(update={"group_rate_per_week": 70.0})
    _, a = _setup()
    _, b = _setup()
    b.next_event_id = 500
    ea = [e for d in range(5) for e in ev.generate_events(a, cfg, 2, d)]
    eb = [e for d in range(5) for e in ev.generate_events(b, cfg, 2, d)]
    assert [e.params["block_id"] for e in ea] == [e.params["block_id"] for e in eb]
    assert ea[0].id != eb[0].id


def test_refusal_messages_do_not_leak_max_rate():
    cfg, st = _setup()
    e = _group_event(st, offered=100.0, max_rate=105.123)
    msg = respond(st, cfg, e, "counter", 120.0)
    assert "105" not in msg
    cfg, st = _setup()
    e = _group_event(st, rooms=cfg.rooms["standard"] + 50, max_rate=105.123)
    with pytest.raises(DecisionError) as ex:
        respond(st, cfg, e, "counter", 120.0)
    assert "105" not in str(ex.value)


def test_group_kinds_label_requests_without_moving_other_draws():
    cfg, st = _setup()
    cfg_k = cfg.model_copy(update={"group_kinds": ["wedding party"], "group_rate_per_week": 7.0})
    cfg_n = cfg.model_copy(update={"group_kinds": [], "group_rate_per_week": 7.0})
    _, st_k = _setup()
    plain, kinded = [], []
    for day in range(20):
        plain += ev.generate_events(st, cfg_n, 0, day)
        kinded += ev.generate_events(st_k, cfg_k, 0, day)
    groups = [e for e in kinded if e.type == "group_request"]
    assert groups and all("Group request (wedding party):" in e.text for e in groups)
    assert [e.params for e in plain] == [e.params for e in kinded]
    assert [e.text.replace(" (wedding party)", "") for e in kinded] == [e.text for e in plain]
