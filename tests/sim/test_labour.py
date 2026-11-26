import pytest

from hotel_rl_env.config import SimParams, load_scenario
from hotel_rl_env.sim import labour as lb
from hotel_rl_env.sim.market import rack_ladder
from hotel_rl_env.sim.state import new_state


def _setup(name="delhi_city_conference", seed=0):
    cfg = load_scenario(name)
    return cfg, new_state(cfg, seed, rack_ladder(cfg, seed))


def _line(st, line):
    return sum(led.lines.get(line, 0.0) for led in st.ledger)


def _with(cfg, **params):
    return cfg.model_copy(update={"params": cfg.params.model_copy(update=params)})


def test_work_and_capacity():
    """India standard: 35 / 25 minutes a departure / stayover, 15 a check-in;
    an FTE works six 8-hour shifts a week."""
    cfg, _ = _setup()
    cfg = _with(cfg, hk_floor_per_room=0.0, fd_floor_per_room=0.0, maint_floor_per_room=0.0)
    w = lb.work_shifts(cfg, departures=10, stayovers=12, arrivals=30, repair_hours=16)
    assert w["housekeeping"] == pytest.approx((10 * 35 + 12 * 25) / 480)
    assert w["front_desk"] == pytest.approx(3 + 30 * 15 / 480)
    assert w["maintenance"] == pytest.approx(2)
    assert lb.capacity_shifts(7) == pytest.approx(6)


def test_work_shifts_add_coverage_floors_per_room():
    cfg = _with(
        load_scenario("delhi_city_conference"),
        hk_floor_per_room=0.04,
        fd_floor_per_room=0.025,
        maint_floor_per_room=0.015,
    )
    assert cfg.total_rooms == 120
    w = lb.work_shifts(cfg, departures=0, stayovers=0, arrivals=0, repair_hours=0)
    assert w == pytest.approx({"housekeeping": 4.8, "front_desk": 6.0, "maintenance": 1.8})
    w = lb.work_shifts(cfg, departures=10, stayovers=12, arrivals=30, repair_hours=16)
    assert w["housekeeping"] == pytest.approx(4.8 + (10 * 35 + 12 * 25) / 480)
    assert w["front_desk"] == pytest.approx(6.0 + 30 * 15 / 480)
    assert w["maintenance"] == pytest.approx(1.8 + 2)


def test_release_pays_release_days_of_shifts():
    cfg, _ = _setup()
    cfg = _with(cfg, release_days=26)
    st = new_state(cfg, 0, rack_ladder(cfg, 0))
    d = st.departments["housekeeping"]
    lb.set_approved(st, cfg, "housekeeping", d.filled - 2, 0)
    assert _line(st, "severance") == pytest.approx(2 * 26 * 8 * d.wage_hourly)


def test_cost_formula():
    p = SimParams()
    c, ph = lb.labour_cost(work=5, capacity=4, wage_hourly=20, p=p)
    assert c == pytest.approx(8 * 20 * 4 + 8 * 1.5 * 20 * 1) and ph == pytest.approx(8)
    c, ph = lb.labour_cost(work=1, capacity=4, wage_hourly=20, p=p)
    assert c == pytest.approx(8 * 20 * 4) and ph == 0  # salaried staff are paid in full
    c, ph = lb.labour_cost(work=1, capacity=4, wage_hourly=20, p=SimParams(paid_floor=0.75))
    assert c == pytest.approx(8 * 20 * 3) and ph == 0  # a 75 % floor


def test_zero_headcount_pays_premium_on_all_work():
    c, ph = lb.labour_cost(work=3, capacity=0, wage_hourly=20, p=SimParams())
    assert c == pytest.approx(8 * 1.5 * 20 * 3) and ph == pytest.approx(24)


def test_pm_within_capacity_never_adds_premium():
    p = SimParams(paid_floor=0.75)  # a floor below 1 shows PM's straight-time cost
    cap, repair = 4.0, 1.0
    spare = lb.pm_shifts_available(repair, cap)
    assert spare == pytest.approx(3)
    base, _ = lb.labour_cost(repair, cap, 20, p)
    prev = base
    for pm in (0.5, 2.0, spare):
        c, ph = lb.labour_cost(repair + pm, cap, 20, p)
        assert ph == 0 and c >= prev
        prev = c
    # above the paid floor (3 of 4 shifts) PM costs straight time; below it, nothing extra
    c_low, _ = lb.labour_cost(repair + 1.0, cap, 20, p)
    assert c_low == pytest.approx(base)
    c_full, _ = lb.labour_cost(cap, cap, 20, p)
    assert c_full == pytest.approx(8 * 20 * cap)
    assert lb.pm_shifts_available(9, 4) == 0


def test_raise_creates_only_missing_requisitions():
    cfg, st = _setup()
    d = st.departments["housekeeping"]
    f = d.filled
    out = lb.set_approved(st, cfg, "housekeeping", f + 3, 0)
    assert len(d.pending) == 3 and out["requisitions"] == 3
    assert _line(st, "recruiting") == pytest.approx(3 * cfg.params.recruit_cost)
    lb.set_approved(st, cfg, "housekeeping", f + 5, 1)
    assert len(d.pending) == 5
    assert _line(st, "recruiting") == pytest.approx(5 * cfg.params.recruit_cost)


def test_lowering_cancels_pending_first_then_releases_with_release_pay():
    cfg, st = _setup()
    d = st.departments["housekeeping"]
    f = d.filled
    lb.set_approved(st, cfg, "housekeeping", f + 2, 0)
    rec = _line(st, "recruiting")
    out = lb.set_approved(st, cfg, "housekeeping", f + 1, 0)
    assert len(d.pending) == 1 and d.filled == f and out["released"] == 0
    assert _line(st, "severance") == 0 and _line(st, "recruiting") == rec  # sunk
    out = lb.set_approved(st, cfg, "housekeeping", f - 2, 0)
    assert d.pending == [] and d.filled == f - 2 and out["released"] == 2
    pay = cfg.params.release_days * 8 * d.wage_hourly  # one month's wages in lieu of notice
    assert _line(st, "severance") == pytest.approx(2 * pay)


def test_requisition_starting_after_season_is_free():
    cfg, st = _setup()
    d = st.departments["maintenance"]
    day = cfg.horizon_days - cfg.params.hire_lead_days
    lb.set_approved(st, cfg, "maintenance", d.filled + 1, day)
    assert len(d.pending) == 1 and _line(st, "recruiting") == 0
    lb.set_approved(st, cfg, "maintenance", d.filled + 2, day - 1)
    assert _line(st, "recruiting") == pytest.approx(cfg.params.recruit_cost)


def test_front_desk_zero_headcount_still_works_floor_at_premium():
    cfg, st = _setup()
    lb.set_approved(st, cfg, "front_desk", 0, 0)
    d = st.departments["front_desk"]
    assert d.filled == 0 and d.pending == []
    w = lb.work_shifts(cfg, 0, 0, 0, 0)["front_desk"]
    c, ph = lb.labour_cost(w, lb.capacity_shifts(d.filled), d.wage_hourly, cfg.params)
    assert w == pytest.approx(cfg.params.fd_floor_shifts + cfg.params.fd_floor_per_room * 120)
    assert c == pytest.approx(8 * 1.5 * d.wage_hourly * w) and ph == pytest.approx(8 * w)


def test_quit_rate_matches_annual():
    cfg, st = _setup()
    d = st.departments["housekeeping"]
    d.approved = d.filled = 100
    n = tot = 0
    for day in range(100):
        before = d.filled
        q = lb.daily_quits(st, cfg, 3, day)["housekeeping"]
        tot += before
        n += q
        d.filled, d.pending = 100, []  # reset to keep 100 exposed
    p = 1 - (1 - cfg.params.quits_annual["housekeeping"]) ** (1 / 365)
    se = (p * (1 - p) / tot) ** 0.5
    assert abs(n / tot - p) < 3 * se


def test_quit_backfills_and_hires_start():
    cfg, st = _setup()
    d = st.departments["housekeeping"]
    d.approved = d.filled = 400
    q = lb.daily_quits(st, cfg, 1, 0)["housekeeping"]
    assert q > 0 and d.filled == 400 - q and len(d.pending) == q
    assert d.pending == [cfg.params.hire_lead_days] * q
    lb.start_hires(st, cfg.params.hire_lead_days)
    assert d.filled == 400 and d.pending == []


def test_quit_shock_multiplies_from_its_day():
    cfg, st = _setup()
    cfg = cfg.model_copy(update={"quit_shocks": [(5, "housekeeping", 3.0)]})

    def total(day):
        n = 0
        for s in range(40):
            st.departments["housekeeping"].approved = st.departments["housekeeping"].filled = 500
            st.departments["housekeeping"].pending = []
            n += lb.daily_quits(st, cfg, s, day)["housekeeping"]
        return n

    assert total(6) > 2 * total(4)


def test_quits_deterministic():
    cfg, a = _setup()
    _, b = _setup()
    for s in (a, b):
        s.departments["housekeeping"].approved = s.departments["housekeeping"].filled = 300
    assert lb.daily_quits(a, cfg, 5, 3) == lb.daily_quits(b, cfg, 5, 3)


def test_hire_lead_zero_starts_next_day():
    """With no notice period, a hire opened on day d starts the next morning (the engine starts
    hires for day d + 1); it used to wait for a start day that had already passed, forever."""
    cfg, st = _setup()
    cfg = _with(cfg, hire_lead_days=0)
    d = st.departments["housekeeping"]
    d.approved = d.filled = 400
    q = lb.daily_quits(st, cfg, 1, 0)["housekeeping"]
    assert q > 0 and d.pending == [0] * q
    lb.start_hires(st, 1)
    assert d.filled == 400 and d.pending == []
