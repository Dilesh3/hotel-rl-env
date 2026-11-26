import pytest

from hotel_rl_env.config import load_scenario
from hotel_rl_env.sim import reservations as rv
from hotel_rl_env.sim.checks import DecisionError
from hotel_rl_env.sim.market import comp_rate, rack_ladder
from hotel_rl_env.sim.state import Booking, GroupBlock, new_state


def _setup(name="delhi_city_conference", seed=0):
    cfg = load_scenario(name)
    st = new_state(cfg, seed, rack_ladder(cfg, seed))
    for r in st.rooms:
        r.status = "in_service"
    return cfg, st


def _book(st, seg="leisure", rtype="standard", arrival=10, nights=1, booked_day=0, **kw):
    b = Booking(
        id=st.next_booking_id,
        segment=seg,
        room_type=rtype,
        arrival=arrival,
        nights=nights,
        rates=[100.0] * nights,
        booked_day=booked_day,
        cancel_day=None,
        no_show=False,
        **kw,
    )
    st.next_booking_id += 1
    rv.add_booking(st, b)
    return b


def test_cancel_split_hits_both_targets():
    pe, pl = rv.cancel_split(0.33, 0.03, 0.01)
    assert pe + pl == pytest.approx(0.33)
    assert (pl + (1 - 0.33) * 0.01) / (1 - pe) == pytest.approx(0.03)


def test_cancel_split_clamps_inconsistent_targets():
    pe, pl = rv.cancel_split(0.2, 0.005, 0.01)
    assert (pe, pl) == (0.2, 0.0)


def _rate(seg, booked, arrival, n=4000):
    hits = [rv.draw_cancellation(seg, booked, arrival, (i + 0.5) / n) for i in range(n)]
    return sum(h is not None for h in hits) / n, hits


def test_short_lead_bookings_cancel_less():
    seg = load_scenario("delhi_city_conference").segment("leisure")
    r30, hits = _rate(seg, 0, 30)
    r2, hits2 = _rate(seg, 28, 30)
    r0, _ = _rate(seg, 30, 30)
    assert r30 == pytest.approx(seg.cancel_overall, abs=0.01)
    assert r2 < r30
    assert r0 == 0.0  # lead 0: no late window, no early window
    assert all(h is not None and 28 <= h <= 29 for h in hits2 if h is not None)
    # early draws land in [booked, arrival - 4], late in [arrival - 3, arrival - 1]
    assert all(h is None or 0 <= h <= 29 for h in hits)
    assert any(h is not None and h <= 26 for h in hits) and any(
        h is not None and h >= 27 for h in hits
    )


def test_late_cancel_clipped_to_booking_day():
    seg = load_scenario("delhi_city_conference").segment("corporate")
    _, hits = _rate(seg, 9, 10)
    assert {h for h in hits if h is not None} <= {9}


def test_no_booking_without_capacity_on_every_night():
    cfg, st = _setup()
    st.overbook = [0] * len(st.bar)
    n_std = cfg.rooms["standard"]
    for _ in range(n_std):
        _book(st, arrival=11, nights=1)  # standard full on night 11 only
    assert rv.capacity_left(st, cfg, 11, "standard") == 0
    assert rv.capacity_left(st, cfg, 10, "standard") == n_std
    made = [rv.try_book(st, cfg, 0, "leisure", 10, 0, idx) for idx in range(300)]
    booked = [b for b in made if b is not None]
    assert booked
    spanning = [b for b in booked if b.last_night >= 11]
    assert spanning and all(b.room_type == "premium" for b in spanning)
    assert any(b.room_type == "standard" and b.last_night == 10 for b in booked)
    assert rv.capacity_left(st, cfg, 11, "standard") == 0


def test_overbooking_limit_is_shared_and_blocks_count():
    cfg, st = _setup()
    st.overbook = [3] * len(st.bar)
    n_std, n_prem = cfg.rooms["standard"], cfg.rooms["premium"]
    for _ in range(n_std + 2):
        _book(st, arrival=10)
    assert rv.capacity_left(st, cfg, 10, "standard") == 1
    for _ in range(n_prem):
        _book(st, rtype="premium", arrival=10)
    assert rv.capacity_left(st, cfg, 10, "premium") == 1  # shared: 3 - 2 already used by standard
    st.groups.append(GroupBlock("g", {10: 1}, 90.0, 0.0, 5, 0.9))
    assert rv.capacity_left(st, cfg, 10, "standard") == 0
    st.groups[0].picked = {10: 1}  # after cut-off the block no longer holds rooms by itself
    assert rv.capacity_left(st, cfg, 10, "standard") == 1


def test_try_book_is_keyed_by_shopper_not_by_id():
    cfg, st = _setup()
    a = rv.try_book(st, cfg, 0, "leisure", 20, 0, 5)
    cfg2, st2 = _setup()
    for i in range(5):  # other shoppers book first, shifting booking ids
        rv.try_book(st2, cfg2, 0, "leisure", 20, 0, i)
    b = rv.try_book(st2, cfg2, 0, "leisure", 20, 0, 5)
    assert (a is None) == (b is None)
    if a and b:
        assert (a.nights, a.cancel_day, a.no_show, a.room_type) == (
            b.nights,
            b.cancel_day,
            b.no_show,
            b.room_type,
        )
    assert rv.shopper_uniforms(0, "leisure", 20, 0, 5) == rv.shopper_uniforms(
        0, "leisure", 20, 0, 5
    )


def test_try_book_records_booking_and_request_count():
    cfg, st = _setup()
    made = [rv.try_book(st, cfg, 1, "corporate", 15, 3, i) for i in range(200)]
    n = sum(b is not None for b in made)
    assert 0 < n < 200
    assert st.requests[(15, 3, "corporate")][1] == n
    assert [b.id for b in st.bookings] == list(range(1, n + 1))
    b = st.bookings[0]
    assert len(b.rates) == b.nights and b.booked_day == 3 and b.arrival == 15


def test_process_cancellations():
    cfg, st = _setup()
    a, b = _book(st), _book(st)
    a.cancel_day = 4
    b.cancel_day = 6
    assert rv.process_cancellations(st, 5) == [a.id]
    assert a.status == "cancelled" and b.status == "booked"


def test_overflow_upgrades_before_walking():
    cfg, st = _setup()
    n_std, n_prem = cfg.rooms["standard"], cfg.rooms["premium"]
    for _ in range(n_std + 2):
        _book(st)
    for _ in range(n_prem - 2):
        _book(st, rtype="premium")
    out = rv.seat_night(st, cfg, 0, 10)
    assert out["upgraded"] == 2 and out["walked"] == 0 and out["walked_ids"] == []
    assert out["occupied"] == {"standard": n_std, "premium": n_prem}
    assert "walk_costs" not in st.today_ledger().lines


def test_walk_order_one_night_leisure_first_and_multi_night_returns():
    cfg, st = _setup()
    n_std = cfg.rooms["standard"]
    for r in st.rooms:
        if r.room_type == "premium":
            r.status = "out_of_order"
    for _ in range(n_std - 2):
        _book(st, seg="corporate", nights=2)
    multi = _book(st, seg="leisure", nights=3, booked_day=5)
    one = _book(st, seg="leisure", nights=1, booked_day=1)
    corp1 = _book(st, seg="corporate", nights=1, booked_day=9)
    out = rv.seat_night(st, cfg, 0, 10)
    assert out["walked_ids"] == [one.id]  # one-night leisure first, despite booking earlier
    assert multi.id in out["seated_ids"] and corp1.id in out["seated_ids"]
    # one more overbooked: now the multi-night leisure guest walks and comes back
    st.bookings.remove(one)
    extra = _book(st, seg="corporate", nights=1)
    out = rv.seat_night(st, cfg, 0, 10)
    assert out["walked_ids"] == [multi.id]
    assert extra.id in out["seated_ids"]
    assert multi.walked_nights == [10]
    nxt = rv.seat_night(st, cfg, 0, 11)
    assert multi.id in nxt["seated_ids"]
    assert not rv.occupying(multi, 10) and rv.occupying(multi, 12)


def test_walk_posts_comp_rate_plus_transport():
    cfg, st = _setup()
    st.day = 10
    for r in st.rooms:
        if r.room_type == "premium":
            r.status = "out_of_order"
    for _ in range(cfg.rooms["standard"] + 2):
        _book(st)
    out = rv.seat_night(st, cfg, 3, 10)
    assert out["walked"] == 2
    want = 2 * (comp_rate(cfg, 3, 10, 10) + cfg.walk_package)
    assert st.today_ledger().lines["walk_costs"] == pytest.approx(want)


def test_premium_overflow_walks_no_downgrade():
    cfg, st = _setup()
    for _ in range(cfg.rooms["premium"] + 1):
        _book(st, rtype="premium")
    out = rv.seat_night(st, cfg, 0, 10)
    assert out["walked"] == 1 and out["upgraded"] == 0
    assert out["occupied"]["standard"] == 0


def _recount(st):
    want = {}
    for b in st.bookings:
        for n in range(b.arrival, b.last_night + 1):
            if rv.occupying(b, n):
                want[(n, b.room_type)] = want.get((n, b.room_type), 0) + 1
    return want


def test_books_index_matches_recount():
    cfg, st = _setup()
    st.overbook = [5] * len(st.bar)
    for i in range(150):
        rv.try_book(st, cfg, 2, "leisure" if i % 2 else "corporate", 10 + i % 5, 0, i)
    for b in st.bookings[::3]:
        b.cancel_day = 1
    rv.process_cancellations(st, 1)
    for b in st.bookings[1::7]:
        if b.status == "booked":
            rv.release_booking(st, b, "no_show")
    for r in st.rooms:
        r.status = "out_of_order"
    out = rv.seat_night(st, cfg, 2, 11)
    assert out["walked"] > 0
    got = {k: v for k, v in st.books.items() if v}
    assert got == _recount(st)
    with pytest.raises(DecisionError):
        rv.try_book(st, cfg, 2, "leisure", cfg.horizon_days, 0, 0)


def test_no_show_guests_are_not_seated():
    cfg, st = _setup()
    a = _book(st)
    b = _book(st)
    b.no_show = True
    assert rv.seat_night(st, cfg, 0, 10)["seated_ids"] == [a.id]


def test_post_night_revenue_and_commission():
    cfg, st = _setup()
    b = _book(st, seg="leisure", nights=2)
    b.rates = [100.0, 120.0]
    assert rv.post_night_revenue(st, cfg, b, 11) == 120.0
    lines = st.today_ledger().lines
    assert lines["room_revenue"] == 120.0
    assert lines["commission"] == pytest.approx(120.0 * cfg.segment("leisure").commission)
    c = _book(st, seg="corporate")
    rv.post_night_revenue(st, cfg, c, 10)
    assert st.today_ledger().lines["commission"] == pytest.approx(
        120.0 * cfg.segment("leisure").commission
    )
