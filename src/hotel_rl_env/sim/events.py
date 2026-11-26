"""Inbox events: group requests, complaints, market news.

Contract with the engine:

- `generate_events(state, cfg, seed, day, departed)` appends the day's new events to
  `state.events` and returns them. Complaints are drawn here only, from `departed`,
  the ids of the bookings that left today (their StayRecords already exist).
- `respond` validates, then mutates; `expire_events` applies each open event's default.
  An event is answerable while it is open; `expire_events(day)` closes events whose
  `deadline_day <= day`, and with `final` closes every open event.
- `group_cutoffs` POSTS the attrition fees to the ledger itself and also returns their sum
  (the engine must not post them again).
- Picked-up rooms become ordinary group Bookings, decomposed per room index k into
  the contiguous runs of nights where more than k rooms were picked; origin ("group", id, n).
  Group bookings never cancel and never no-show. Ancillary revenue (block `ancillary` per
  room-night x `ancillary_margin`) is posted by the engine, not here.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from hotel_rl_env.config import ScenarioConfig
from hotel_rl_env.currency import rupees
from hotel_rl_env.rng import stream
from hotel_rl_env.sim import guests, reservations
from hotel_rl_env.sim.checks import DecisionError, as_number
from hotel_rl_env.sim.demand import _poisson_inverse
from hotel_rl_env.sim.market import comp_rate
from hotel_rl_env.sim.state import Booking, Event, GroupBlock, HotelState

# Judgment constants
GROUP_NIGHTS = (2, 4)  # block length, nights
GROUP_SIZE_FRAC = (0.08, 0.20)  # block rooms as a share of standard rooms
GROUP_MIN_ROOMS = 4
GROUP_LEAD = (7, 40)  # first night is this many days after the request
SEVERITY_P = {"mild": 0.5, "moderate": 0.35, "severe": 0.15}
CUE_OWN = 0.7  # tone cue drawn from the severity's own list, else from a neighbour's

SEVERITIES = ("mild", "moderate", "severe")
_CUES = {
    "mild": [
        "A small thing, but worth passing on.",
        "Not a big deal, though I was a little disappointed.",
        "Just a note for the manager.",
    ],
    "moderate": [
        "I am unhappy and expected much better for the price.",
        "This was not acceptable and I would like it looked into.",
        "I am disappointed and considering not returning.",
    ],
    "severe": [
        "This was the worst stay I have had and I want something done.",
        "I am furious; this was completely unacceptable.",
        "I will be telling everyone and posting a review.",
    ],
}


@dataclass(frozen=True)
class EventSpec:
    options: list[str]
    default: str | None
    deadline: int


EVENT_SPECS: dict[str, EventSpec] = {
    "group_request": EventSpec(["accept", "decline", "counter"], "decline", 3),
    "complaint": EventSpec(["apologize", "refund", "ignore"], "ignore", 2),
    "market_news": EventSpec([], None, 1),
}


def _new_event(
    state: HotelState,
    kind: str,
    day: int,
    text: str,
    params: dict[str, Any],
    hidden: dict[str, Any],
) -> Event:
    spec = EVENT_SPECS[kind]
    ev = Event(
        id=f"E{state.next_event_id}",
        type=kind,
        created_day=day,
        deadline_day=day + spec.deadline,
        text=text,
        options=list(spec.options),
        default_option=spec.default,
        params=params,
        hidden=hidden,
    )
    state.next_event_id += 1
    state.events.append(ev)
    return ev


def refund_threshold(cfg: ScenarioConfig, severity: str) -> float:
    """The smallest refund that settles a complaint of `severity` (hidden): a
    share of the scenario's comp base, so it scales with the hotel."""
    return cfg.params.refund_threshold_frac[severity] * cfg.comp_base


def _group_requests(state: HotelState, cfg: ScenarioConfig, seed: int, day: int) -> list[Event]:
    p = cfg.params
    n = _poisson_inverse(float(stream(seed, "groups", day).random()), cfg.group_rate_per_week / 7)
    out = []
    for k in range(n):
        rng = stream(seed, "groups", day, k)
        length = int(rng.integers(GROUP_NIGHTS[0], GROUP_NIGHTS[1] + 1))
        lo, hi = day + GROUP_LEAD[0], min(day + GROUP_LEAD[1], cfg.horizon_days - length)
        if hi < lo:  # the block would run past the last night: no request
            continue
        first = int(rng.integers(lo, hi + 1))
        std = cfg.rooms["standard"]
        rooms = max(GROUP_MIN_ROOMS, round(std * float(rng.uniform(*GROUP_SIZE_FRAC))))
        nights = {first + i: rooms for i in range(length)}
        comps = [comp_rate(cfg, seed, nt, day) for nt in nights]
        offered = float(round((1 - p.group_discount) * sum(comps) / len(comps)))  # whole rupees
        max_rate = offered * (1 + float(rng.uniform(*p.group_max_premium)))
        pickup = float(rng.uniform(*p.group_pickup))
        params = {
            "nights": nights,
            "block_id": f"G{day}-{k}",
            "offered": offered,
            "ancillary": cfg.ancillary_per_room_night,
            "cutoff_day": first - p.group_cutoff_days,
        }
        kind = ""
        if cfg.group_kinds:  # text only, from its own stream
            pick = int(stream(seed, "group_kind", day, k).integers(len(cfg.group_kinds)))
            kind = f" ({cfg.group_kinds[pick]})"
        text = (
            f"Group request{kind}: {rooms} rooms for nights {first}-{first + length - 1} "
            f"at {rupees(offered)} per room-night (room-night ancillary spend about "
            f"{rupees(cfg.ancillary_per_room_night)}). Rooms not picked up by day "
            f"{params['cutoff_day']} are released; a shortfall beyond "
            f"{p.group_attrition_allow:.0%} pays {p.group_attrition_damages:.0%} of the rate."
        )
        out.append(
            _new_event(
                state, "group_request", day, text, params, {"max_rate": max_rate, "pickup": pickup}
            )
        )
    return out


def _tone(severity: str, u: list[float]) -> str:
    i = SEVERITIES.index(severity)
    if u[0] < CUE_OWN:
        pool = severity
    else:
        near = [SEVERITIES[j] for j in (i - 1, i + 1) if 0 <= j < 3]
        pool = near[int(u[1] * len(near)) % len(near)]
    cues = _CUES[pool]
    return cues[int(u[2] * len(cues)) % len(cues)]


def _complaints(
    state: HotelState, cfg: ScenarioConfig, seed: int, day: int, departed: Iterable[int]
) -> list[Event]:
    wanted = set(departed)
    out = []
    for b in state.bookings:
        if b.id not in wanted:
            continue
        u = stream(seed, "complaint", *b.origin).random(6)
        if float(u[0]) >= cfg.params.complaint_rate:
            continue
        acc, severity = 0.0, "severe"
        for s in SEVERITIES:
            acc += SEVERITY_P[s]
            if float(u[1]) < acc:
                severity = s
                break
        value = round(
            sum(
                r
                for n, r in zip(range(b.arrival, b.last_night + 1), b.rates, strict=True)
                if n not in b.walked_nights
            ),
            2,
        )
        cue = _tone(severity, [float(x) for x in u[2:5]])
        text = (
            f"Guest complaint about booking {b.id} ({b.nights} nights, {rupees(value)} paid). {cue}"
        )
        out.append(
            _new_event(
                state,
                "complaint",
                day,
                text,
                {"booking_id": b.id, "stay_value": value},
                {"severity": severity},
            )
        )
    return out


def generate_events(
    state: HotelState, cfg: ScenarioConfig, seed: int, day: int, departed: Iterable[int] = ()
) -> list[Event]:
    """The day's new events: group requests, complaints from `departed`, market news."""
    out = _group_requests(state, cfg, seed, day)
    out += _complaints(state, cfg, seed, day, departed)
    for s in cfg.shocks:
        if s.news_day == day:
            direction = "lift" if s.mult > 1 else "cut"
            text = (
                f"Market news: {s.name}, nights {s.nights[0]}-{s.nights[1]}; "
                f"expected to {direction} demand. The comp set is repricing."
            )
            out.append(
                _new_event(
                    state, "market_news", day, text, {"shock": s.name, "nights": s.nights}, {}
                )
            )
    return out


# --- group blocks ---------------------------------------------------------------------------


def contracted_blocks(cfg: ScenarioConfig) -> list[GroupBlock]:
    """The scenario's contracted groups as blocks (pickup known); place with `add_block`."""
    return [
        GroupBlock(
            id=f"C{i}",
            nights=dict(g.nights),
            rate=g.rate,
            ancillary=g.ancillary,
            cutoff_day=min(g.nights) - cfg.params.group_cutoff_days,
            pickup_frac=g.pickup,
            contracted=True,
        )
        for i, g in enumerate(cfg.contracted_groups)
    ]


def _runs(nights: list[int]) -> list[list[int]]:
    """Split sorted nights into runs of consecutive nights."""
    runs: list[list[int]] = []
    for n in nights:
        if runs and n == runs[-1][-1] + 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    return runs


def _cut(state: HotelState, cfg: ScenarioConfig, block: GroupBlock) -> float:
    """Apply the block's pickup: create bookings for picked rooms, release the rest, post and
    return the attrition fee."""
    p = cfg.params
    picked = {n: round(r * block.pickup_frac) for n, r in block.nights.items()}
    block.picked = picked
    fee = 0.0
    for n, rooms in block.nights.items():
        short = rooms - picked[n]
        fee += (
            p.group_attrition_damages
            * block.rate
            * max(0.0, short - p.group_attrition_allow * rooms)
        )
    idx = 0
    for k in range(max(picked.values(), default=0)):
        for run in _runs(sorted(n for n, c in picked.items() if c > k)):
            b = Booking(
                id=state.next_booking_id,
                segment="group",
                room_type="standard",
                arrival=run[0],
                nights=len(run),
                rates=[block.rate] * len(run),
                booked_day=state.day,
                cancel_day=None,
                no_show=False,
                group_id=block.id,
                origin=("group", block.id, idx),
            )
            state.next_booking_id += 1
            idx += 1
            reservations.add_booking(state, b)
    if fee:
        state.post("attrition_fees", fee)
    return fee


def add_block(state: HotelState, cfg: ScenarioConfig, block: GroupBlock, day: int) -> float:
    """Put a block on the books; one already inside its cut-off is cut at once (pickup known).
    Returns the attrition fee posted now (0 if the cut-off is still ahead)."""
    state.groups.append(block)
    return _cut(state, cfg, block) if block.cutoff_day <= day else 0.0


def group_cutoffs(state: HotelState, cfg: ScenarioConfig, day: int) -> float:
    """Cut every block whose cut-off is `day`; returns (and has posted) the attrition fees."""
    return sum(
        _cut(state, cfg, g) for g in state.groups if g.picked is None and g.cutoff_day == day
    )


# --- answering and expiry -------------------------------------------------------------------


def _stay_record_swap(state: HotelState, cfg: ScenarioConfig, booking_id: int) -> None:
    """Replace the booking's one "stay" record (a walk record of the same booking stays)."""
    idx = [
        i for i, r in enumerate(state.stays) if r.booking_id == booking_id and r.reason == "stay"
    ]
    assert len(idx) == 1, f"booking {booking_id} needs exactly one stay record, has {len(idx)}"
    state.stays[idx[0]] = guests.complaint_override(state.stays[idx[0]], cfg.params)


def _close(
    state: HotelState,
    cfg: ScenarioConfig,
    ev: Event,
    status: str,
    option: str | None = None,
    amount: float | None = None,
) -> None:
    ev.status, ev.chosen, ev.amount = status, option, amount
    if ev.type == "complaint" and status != "resolved":
        _stay_record_swap(state, cfg, ev.params["booking_id"])


def _accept_group(state: HotelState, cfg: ScenarioConfig, ev: Event, rate: float) -> None:
    pr = ev.params
    block = GroupBlock(
        id=pr["block_id"],
        nights=dict(pr["nights"]),
        rate=rate,
        ancillary=pr["ancillary"],
        cutoff_day=pr["cutoff_day"],
        pickup_frac=ev.hidden["pickup"],
    )
    add_block(state, cfg, block, state.day)


def respond(
    state: HotelState, cfg: ScenarioConfig, event: Event, option: str, amount: object = None
) -> str:
    """Answer an open event. Raises DecisionError (nothing changed) on invalid input."""
    if event.status != "open":
        raise DecisionError(f"event {event.id} is already {event.status}")
    if option not in event.options:
        raise DecisionError(f"option must be one of {event.options}, got {option!r}")
    pr = event.params
    if event.type == "group_request":
        amt = None
        if option == "counter":
            if amount is None:
                raise DecisionError("counter needs an amount (the rate per room-night)")
            amt = as_number("amount", amount)
            if amt <= pr["offered"]:
                offered = rupees(pr["offered"])
                raise DecisionError(f"a counter must exceed the offered rate {offered}")
        if option != "decline":
            for n, r in pr["nights"].items():
                if reservations.capacity_left(state, cfg, n, "standard", use_limit=False) < r:
                    raise DecisionError(f"not enough rooms free on night {n} for the block")
        if option == "decline":
            _close(state, cfg, event, "declined", option)
            return "Group declined."
        if option == "accept":
            _accept_group(state, cfg, event, pr["offered"])
            _close(state, cfg, event, "accepted", option)
            return f"Group accepted at {rupees(pr['offered'])}."
        assert amt is not None
        if amt <= event.hidden["max_rate"]:
            _accept_group(state, cfg, event, amt)
            _close(state, cfg, event, "accepted", option, amt)
            return f"Counter accepted: the group books at {rupees(amt, paise=True)}."
        _close(state, cfg, event, "lost", option, amt)
        return "Counter refused: the group took its business elsewhere."
    # complaint
    sev = event.hidden["severity"]
    if option == "refund":
        if amount is None:
            raise DecisionError("refund needs an amount")
        amt = as_number("amount", amount)
        if not 0 < amt <= pr["stay_value"]:
            most = rupees(pr["stay_value"], paise=True)
            raise DecisionError(f"refund must be above 0 and at most {most}")
        state.post("refunds", amt)
        ok = amt >= refund_threshold(cfg, sev)
        _close(state, cfg, event, "resolved" if ok else "unresolved", option, amt)
        return (
            "Refund issued; the guest is satisfied."
            if ok
            else "Refund issued; the guest is not satisfied."
        )
    ok = option == "apologize" and sev == "mild"
    _close(state, cfg, event, "resolved" if ok else "unresolved", option)
    return "Apology accepted." if ok else "The complaint stands unresolved."


def expire_events(state: HotelState, cfg: ScenarioConfig, day: int, final: bool) -> None:
    """Close open events past their deadline (all of them if `final`) with their defaults.
    Declined groups cost nothing; unresolved complaints take the stay-record override."""
    for ev in state.events:
        if ev.status != "open" or not (final or ev.deadline_day <= day):
            continue
        _close(state, cfg, ev, "expired", ev.default_option)
