"""Mutable simulation state (plain dataclasses)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hotel_rl_env.config import DEPARTMENTS, ScenarioConfig
from hotel_rl_env.rng import stream

# Room statuses: a broken room is out of order while repaired, then returning (back in service
# from the next morning).
IN_SERVICE = "in_service"
OUT_OF_ORDER = "out_of_order"
RETURNING = "returning"
# Booking statuses that hold a room (booked ahead or in house).
ACTIVE_BOOKINGS = ("booked", "in_house")

REVENUE_LINES = ("room_revenue", "ancillary", "attrition_fees")
COST_LINES = (
    "commission",
    "wages",
    "recruiting",
    "severance",
    "variable_costs",
    "fixed_costs",
    "repair_parts",
    "marketing",
    "walk_costs",
    "refunds",
    "event_costs",
)


@dataclass
class Booking:
    """status: booked | in_house | departed | cancelled | no_show.

    segment is a transient segment or "group" (group-block bookings, group_id set).
    `no_show` is decided at booking time.
    """

    id: int
    segment: str
    room_type: str
    arrival: int
    nights: int
    rates: list[float]
    booked_day: int
    cancel_day: int | None
    no_show: bool
    group_id: str | None = None
    status: str = "booked"
    seated_type: str | None = None
    walked_nights: list[int] = field(default_factory=list)
    conditions: list[float] = field(default_factory=list)  # room condition each night stayed
    # Stable key for common random numbers: (segment, night, request day, shopper
    # index) for transient bookings, ("group", group_id, index) for group bookings.
    origin: tuple[str | int, ...] = ()

    @property
    def last_night(self) -> int:
        return self.arrival + self.nights - 1

    @property
    def departure_day(self) -> int:
        return self.arrival + self.nights


@dataclass
class Room:
    id: str
    room_type: str
    condition: float
    last_pm_day: int
    status: str = IN_SERVICE  # IN_SERVICE | OUT_OF_ORDER | RETURNING
    repair_hours_left: float = 0.0
    tier: str = ""  # the repair tier while out of order, "" otherwise


@dataclass
class Department:
    approved: int
    filled: int
    pending: list[int]  # start days of hires in the pipeline
    wage_hourly: float


@dataclass
class GroupBlock:
    id: str
    nights: dict[int, int]  # night -> rooms
    rate: float
    ancillary: float
    cutoff_day: int
    pickup_frac: float  # hidden
    picked: dict[int, int] | None = None  # set at cut-off
    contracted: bool = False


@dataclass
class StayRecord:
    """reason: stay | walk | complaint."""

    booking_id: int
    day: int
    weight: float
    score: float
    clean: float
    condition: float
    service: float
    value: float
    reason: str = "stay"
    origin: tuple[str | int, ...] = ()  # the booking's origin key (survey draws)


@dataclass
class Event:
    id: str
    type: str
    created_day: int
    deadline_day: int
    text: str
    options: list[str]
    default_option: str | None
    params: dict[str, Any]
    hidden: dict[str, Any]
    status: str = "open"
    chosen: str | None = None
    amount: float | None = None


@dataclass
class DayLedger:
    day: int
    lines: dict[str, float] = field(default_factory=dict)

    def add(self, line: str, amount: float) -> None:
        if line not in REVENUE_LINES and line not in COST_LINES:
            raise KeyError(line)
        self.lines[line] = self.lines.get(line, 0.0) + amount

    @property
    def revenue(self) -> float:
        return sum(self.lines.get(k, 0.0) for k in REVENUE_LINES)

    @property
    def costs(self) -> float:
        return sum(self.lines.get(k, 0.0) for k in COST_LINES)

    @property
    def profit(self) -> float:
        return self.revenue - self.costs


@dataclass
class NightStats:
    day: int
    occupied: dict[str, int]
    arrivals: int
    departures: int
    stayovers: int
    walked: int
    upgraded: int
    no_shows: int
    cancellations: int
    bookings: int
    shoppers: dict[str, int]
    room_revenue: float
    comp_rate: float
    comp_occupancy: float
    work: dict[str, float]
    capacity: dict[str, float]
    premium_hours: dict[str, float]
    # rooms not in service at the day's close: under repair, broken today, or repaired today
    # (returning: back in service tomorrow morning); X19
    out_of_order: int = 0
    pm_overdue: int = 0  # rooms past the PM threshold after the day's PM (all statuses); X19
    breakdowns: int = 0  # rooms that broke down today (the flash report's "new" out of order)
    pm_visits: int = 0


@dataclass
class HotelState:
    day: int
    rooms: list[Room]
    bar: list[float]  # per night
    overbook: list[int]  # per night
    departments: dict[str, Department]
    marketing_budget: float
    bookings: list[Booking] = field(default_factory=list)
    groups: list[GroupBlock] = field(default_factory=list)
    adstock: list[float] = field(default_factory=list)  # per day spend history
    stays: list[StayRecord] = field(default_factory=list)
    survey: list[dict[str, Any]] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    ledger: list[DayLedger] = field(default_factory=list)
    night_stats: list[NightStats] = field(default_factory=list)
    counters: dict[str, int] = field(default_factory=dict)
    # (stay night, request day, segment) -> [shoppers, bookings]
    requests: dict[tuple[int, int, str], list[int]] = field(default_factory=dict)
    # (night, room_type) -> active bookings occupying that night; maintained only through
    # sim.reservations.add_booking / release_booking / seat_night (O(1) capacity_left)
    books: dict[tuple[int, str], int] = field(default_factory=dict)
    next_booking_id: int = 1
    next_event_id: int = 1

    def today_ledger(self) -> DayLedger:
        for led in self.ledger:
            if led.day == self.day:
                return led
        led = DayLedger(self.day)
        self.ledger.append(led)
        return led

    def post(self, line: str, amount: float) -> None:
        self.today_ledger().add(line, amount)


def new_state(cfg: ScenarioConfig, seed: int, bar: list[float]) -> HotelState:
    p = cfg.params
    rng = stream(seed, "initial_rooms")
    c0, c1 = cfg.start_condition
    age0, age1 = cfg.start_pm_age
    rooms: list[Room] = []
    for rtype, count in cfg.rooms.items():
        prefix = rtype[0].upper()
        for i in range(1, count + 1):
            rooms.append(
                Room(
                    id=f"{prefix}-{i:03d}",
                    room_type=rtype,
                    condition=float(rng.uniform(c0, c1)),
                    last_pm_day=-int(rng.integers(age0, age1 + 1)),
                )
            )
    standard = [r for r in rooms if r.room_type == "standard"]
    n_major = min(cfg.start_major_repairs, len(standard))
    pick = stream(seed, "initial_major_repairs").choice(len(standard), size=n_major, replace=False)
    for idx in sorted(int(i) for i in pick):
        r = standard[idx]
        r.status = OUT_OF_ORDER
        r.tier = "major"
        r.repair_hours_left = p.repair_tiers["major"].hours
    departments = {
        d: Department(
            approved=cfg.start_headcount[d],
            filled=cfg.start_headcount[d],
            pending=[],
            wage_hourly=p.wage_hourly[d],
        )
        for d in DEPARTMENTS
    }
    st = HotelState(
        day=0,
        rooms=rooms,
        bar=list(bar),
        overbook=[0] * len(bar),
        departments=departments,
        marketing_budget=cfg.start_marketing,
    )
    st.counters["pm_overdue_start"] = sum(1 for r in rooms if -r.last_pm_day > p.pm_overdue_days)
    return st
