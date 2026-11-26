import pytest

from hotel_rl_env.config import load_scenario
from hotel_rl_env.sim.checks import DecisionError, as_int, as_number
from hotel_rl_env.sim.state import DayLedger, new_state


def _state(name: str = "delhi_city_conference", seed: int = 0):
    cfg = load_scenario(name)
    return cfg, new_state(cfg, seed, [100.0] * (cfg.horizon_days + 90))


def test_deterministic_per_seed():
    _, a = _state(seed=3)
    _, b = _state(seed=3)
    _, c = _state(seed=4)
    assert a == b
    assert a != c


def test_room_counts_and_ids():
    cfg, st = _state()
    for rtype, n in cfg.rooms.items():
        ids = [r.id for r in st.rooms if r.room_type == rtype]
        assert len(ids) == n
        assert ids[0] == f"{rtype[0].upper()}-001"
        assert ids[-1] == f"{rtype[0].upper()}-{n:03d}"
    assert len({r.id for r in st.rooms}) == cfg.total_rooms
    lo, hi = cfg.start_condition
    assert all(lo <= r.condition <= hi for r in st.rooms)
    assert all(d.filled == d.approved for d in st.departments.values())


def test_major_repairs_out_of_order():
    cfg, st = _state("nagpur_aging_property")
    assert cfg.start_major_repairs > 0
    major = [r for r in st.rooms if r.tier == "major"]
    assert len(major) == cfg.start_major_repairs
    assert all(
        r.status == "out_of_order"
        and r.room_type == "standard"
        and r.repair_hours_left == cfg.params.repair_tiers["major"].hours
        for r in major
    )
    assert all(r.status == "in_service" for r in st.rooms if r.tier != "major")


def test_pm_ages_and_overdue_counter():
    cfg, st = _state()
    assert all(0 <= -r.last_pm_day <= 120 for r in st.rooms)
    n = sum(1 for r in st.rooms if -r.last_pm_day > cfg.params.pm_overdue_days)
    assert st.counters["pm_overdue_start"] == n


def test_ledger_profit():
    led = DayLedger(0)
    led.add("room_revenue", 100)
    led.add("wages", 30)
    assert led.profit == 70
    with pytest.raises(KeyError):
        led.add("bogus", 1)


def test_state_post_and_today_ledger():
    _, st = _state()
    st.post("room_revenue", 50)
    st.post("wages", 20)
    assert st.today_ledger().profit == 30
    assert len(st.ledger) == 1


def test_decision_error_carries_entries():
    e = DecisionError("bad", ["a", "b"])
    assert str(e) == "bad" and e.errors == ["a", "b"]


def test_attrition_fees_is_a_revenue_line():
    led = DayLedger(0)
    led.add("attrition_fees", 40)
    assert led.revenue == 40 and led.profit == 40


@pytest.mark.parametrize("fn,args", [(as_int, ("n", 1.5)), (as_number, ("x", True))])
def test_checks_raise_decision_error(fn, args):
    with pytest.raises(DecisionError):
        fn(*args)


def test_as_number_describes_an_integer_too_long_to_write() -> None:
    """str() of a 5,000-digit integer raises; the error says how long it is instead of crashing."""
    with pytest.raises(DecisionError, match="more than 4,300 digits"):
        as_number("x", 10**5000)


@pytest.mark.parametrize(
    "fn,args",
    [(as_int, ("n", [10**5000])), (as_number, ("x", {"a": 10**5000}))],
)
def test_checks_describe_a_value_too_long_to_write(fn, args) -> None:
    """A value holding an integer Python cannot write is described, not repr()'d into a crash."""
    with pytest.raises(DecisionError, match="too long to write"):
        fn(*args)
