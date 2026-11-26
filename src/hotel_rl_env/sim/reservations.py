"""Reservations: capacity, booking, cancellation timing, no-shows, seating and walks.

Contract with the engine, which owns the order of the day:

- `try_book` turns one shopper into a Booking (or nothing). It bumps only the *bookings* count of
  `state.requests[(night, day, segment)]`; the engine records the shopper count (`[shoppers, _]`).
- Cancellation (`cancel_day`) and no-show are decided at booking time.
  `process_cancellations(state, day)` flips every booked booking with `cancel_day <= day` to
  "cancelled"; the engine calls it after the day's new bookings and before the night's
  arrivals, so a late cancel can fall on the booking day itself, hence `<=`.
- `seat_night` is called once per night after the engine applied no-shows (status "no_show").
  It decides who is seated, upgraded or walked and posts the walk cost. It does NOT change
  `status` (the engine flips seated arrivals to "in_house", and `seated_ids` are the guests who
  slept here). A walked booking keeps its status: `night in walked_nights` marks the lost night,
  and a walked multi-night guest is seated again the next night.
- Revenue is per night: `post_night_revenue` for each id in `seated_ids` (an upgrade pays the
  rate booked). Walked guests pay nothing for the walked night.
"""

from __future__ import annotations

from typing import Any

from hotel_rl_env.config import ScenarioConfig, SegmentParams
from hotel_rl_env.rng import stream
from hotel_rl_env.sim.checks import DecisionError
from hotel_rl_env.sim.demand import OPTIONS, choice_probs, los_from_uniform, stay_guest_price
from hotel_rl_env.sim.market import comp_rate
from hotel_rl_env.sim.state import ACTIVE_BOOKINGS, IN_SERVICE, Booking, HotelState


def cancel_split(overall: float, late_wash: float, no_show: float) -> tuple[float, float]:
    """(p_early, p_late) with p_early + p_late = overall and
    (p_late + (1 - overall) * no_show) / (1 - p_early) = late_wash.

    Solving: p_late = (1 - overall)(late_wash - no_show)/(1 - late_wash). It is clamped to
    [0, overall] when the targets are inconsistent (late wash below the no-show rate).
    """
    p_late = (1.0 - overall) * (late_wash - no_show) / (1.0 - late_wash)
    p_late = min(max(p_late, 0.0), overall)
    return overall - p_late, p_late


def draw_cancellation(seg: SegmentParams, booked_day: int, arrival: int, u: float) -> int | None:
    """The day a booking cancels, or None. One uniform decides whether, which window and when.

    Early: uniform over [booked_day, arrival - 4]; with a lead under 4 days the window is empty
    and the draw becomes no cancellation. Late: uniform over [arrival - 3, arrival - 1], clipped
    to >= booked_day; with lead 0 there is no late window, so no late cancellation.
    """
    p_early, p_late = cancel_split(seg.cancel_overall, seg.late_wash, seg.no_show)
    if u < p_early:
        lo, hi = booked_day, arrival - 4
        if hi < lo:
            return None
        frac = u / p_early
    elif u < p_early + p_late:
        lo, hi = max(arrival - 3, booked_day), arrival - 1
        if hi < lo:
            return None
        frac = (u - p_early) / p_late
    else:
        return None
    return lo + min(int(frac * (hi - lo + 1)), hi - lo)


def occupying(b: Booking, night: int) -> bool:
    """Is the booking on the books for `night` (active, in its stay, not walked that night)?"""
    return (
        b.status in ACTIVE_BOOKINGS
        and b.arrival <= night <= b.last_night
        and night not in b.walked_nights
    )


def booked_count(state: HotelState, room_type: str, night: int) -> int:
    return state.books.get((night, room_type), 0)


def add_booking(state: HotelState, b: Booking) -> None:
    """Put an active booking on the books and into the per-night index."""
    state.bookings.append(b)
    for n in range(b.arrival, b.last_night + 1):
        if n not in b.walked_nights:
            state.books[(n, b.room_type)] = state.books.get((n, b.room_type), 0) + 1


def release_booking(state: HotelState, b: Booking, status: str) -> None:
    """Set a booked/in-house booking to a non-active status ("cancelled", "no_show", ...) and
    remove its remaining nights from the index. The engine must use this for every such change."""
    if b.status in ACTIVE_BOOKINGS:
        for n in range(b.arrival, b.last_night + 1):
            if n not in b.walked_nights:
                state.books[(n, b.room_type)] -= 1
    b.status = status


def block_rooms(state: HotelState, night: int) -> int:
    """Rooms held by group blocks not yet cut off (picked is None); counted as standard."""
    return sum(g.nights.get(night, 0) for g in state.groups if g.picked is None)


def sellable(state: HotelState, room_type: str) -> int:
    return sum(1 for r in state.rooms if r.room_type == room_type and r.status == IN_SERVICE)


def capacity_left(
    state: HotelState,
    cfg: ScenarioConfig,
    night: int,
    room_type: str,
    sell: dict[str, int] | None = None,
    *,
    use_limit: bool = True,
) -> int:
    """Rooms of `room_type` still bookable for `night`, never negative.

    min(hotel-wide, type-wide), where hotel-wide = sellable rooms + the night's overbooking limit
    - all rooms on the books, and type-wide = the type's sellable rooms + the limit - its books.
    Standard and premium thus draw on one shared limit; unpicked group-block rooms count (as
    standard) from acceptance. Conservative: it never counts on upgrades to book
    more standard rooms than the limit allows.

    `sell` (rooms in service per type) may be passed by a caller that knows no room changes
    status meanwhile (the engine's booking step); it saves rescanning the rooms.

    `use_limit=False` leaves the overbooking limit out: a group block needs physical rooms in
    service, since a walked group member is a contract breach, not a transient oversell.
    No overbooking allowance applies.
    """
    if sell is None:
        sell = {t: sellable(state, t) for t in cfg.rooms}
    limit = state.overbook[night] if use_limit and night < len(state.overbook) else 0
    blocks = block_rooms(state, night)
    books = {t: booked_count(state, t, night) for t in cfg.rooms}
    books["standard"] = books.get("standard", 0) + blocks
    total_left = sum(sell.values()) + limit - sum(books.values())
    type_left = sell[room_type] + limit - books.get(room_type, 0)
    return max(0, min(total_left, type_left))


def shopper_uniforms(
    seed: int, segment: str, night: int, day: int, idx: int
) -> tuple[float, float, float, float]:
    """(choice, length of stay, cancellation, no-show) uniforms of one shopper.

    Keyed by (segment, night, request day, shopper index), never by booking id, so
    changing one price cannot shift another shopper's draws.
    """
    u = stream(seed, "shopper", segment, night, day, idx).random(4)
    return float(u[0]), float(u[1]), float(u[2]), float(u[3])


def try_book(
    state: HotelState,
    cfg: ScenarioConfig,
    seed: int,
    segment: str,
    night: int,
    day: int,
    shopper_idx: int,
    sell: dict[str, int] | None = None,
) -> Booking | None:
    """One shopper wants to arrive on `night` (request day `day`). Returns the Booking or None.

    Replaces the brief's (night_from, nights, choice_u): the length of stay and every other
    uniform come from the shopper's own keyed stream. The stay is cut at the horizon.
    A type is offered only if it has capacity on every night of the stay; the shopper then
    chooses by `choice_probs` (outside = no booking). `sell`: see `capacity_left`.
    """
    if not 0 <= night < cfg.horizon_days:
        raise DecisionError(f"night {night} is outside the season (0..{cfg.horizon_days - 1})")
    seg = cfg.segment(segment)
    u_choice, u_los, u_cancel, u_noshow = shopper_uniforms(seed, segment, night, day, shopper_idx)
    nights = max(1, min(los_from_uniform(seg, u_los), cfg.horizon_days - night))
    avail = {
        t
        for t in cfg.rooms
        if all(capacity_left(state, cfg, n, t, sell) > 0 for n in range(night, night + nights))
    }
    diff = cfg.premium_differential
    g_std = stay_guest_price(cfg.params, state.bar, night, nights, "standard", diff)
    g_prem = stay_guest_price(cfg.params, state.bar, night, nights, "premium", diff)
    probs = choice_probs(cfg, segment, g_std, g_prem, comp_rate(cfg, seed, night, day), avail)
    acc = 0.0
    chosen = "outside"
    for opt in OPTIONS:
        acc += probs[opt]
        if u_choice < acc:
            chosen = opt
            break
    if chosen == "outside":
        return None
    extra = diff if chosen == "premium" else 0.0
    cancel_day = draw_cancellation(seg, day, night, u_cancel)
    booking = Booking(
        id=state.next_booking_id,
        segment=segment,
        room_type=chosen,
        arrival=night,
        nights=nights,
        rates=[state.bar[n] + extra for n in range(night, night + nights)],
        booked_day=day,
        cancel_day=cancel_day,
        no_show=cancel_day is None and u_noshow < seg.no_show,
        origin=(segment, night, day, shopper_idx),
    )
    state.next_booking_id += 1
    add_booking(state, booking)
    state.requests.setdefault((night, day, segment), [0, 0])[1] += 1
    return booking


def process_cancellations(state: HotelState, day: int) -> list[int]:
    """Cancel every booked booking whose `cancel_day <= day`; returns their ids."""
    ids = []
    for b in state.bookings:
        if b.status == "booked" and b.cancel_day is not None and b.cancel_day <= day:
            release_booking(state, b, "cancelled")
            ids.append(b.id)
    return ids


def post_night_revenue(state: HotelState, cfg: ScenarioConfig, b: Booking, night: int) -> float:
    """Post one sold night's room revenue (and the segment's commission) and return the revenue."""
    rate = b.rates[night - b.arrival]
    state.post("room_revenue", rate)
    commission = cfg.segment(b.segment).commission if b.segment != "group" else 0.0
    if commission:
        state.post("commission", rate * commission)
    return rate


def _walk_rank(b: Booking) -> tuple[int, int, int]:
    """Lower walks first: one-night leisure, other leisure, corporate, group, then in-house
    guests last; the latest booker first within a rank."""
    if b.status == "in_house":
        tier = 4
    elif b.segment == "group":
        tier = 3
    elif b.segment == "corporate":
        tier = 2
    else:
        tier = 0 if b.nights == 1 else 1
    return tier, -b.booked_day, -b.id


def seat_night(state: HotelState, cfg: ScenarioConfig, seed: int, night: int) -> dict[str, Any]:
    """Seat the night's guests; upgrade, then walk, the overflow.

    Returns {"upgraded", "walked", "walked_ids", "seated_ids", "occupied"}.
    Standard overflow goes into free premium rooms first (an upgrade), then walks in `_walk_rank`
    order; premium overflow walks (no downgrade). Each walk posts comp_rate(night, day=night) +
    `cfg.walk_package` to `walk_costs`; the walked night earns nothing and is appended to the
    booking's `walked_nights`.
    """
    guests = [b for b in state.bookings if occupying(b, night) and not b.no_show]
    for b in guests:
        b.seated_type = b.room_type
    cap = {t: sellable(state, t) for t in cfg.rooms}
    by_type = {
        t: sorted((b for b in guests if b.room_type == t), key=_walk_rank) for t in cfg.rooms
    }
    walked: list[Booking] = []

    def overflow(t: str) -> int:
        return max(0, len(by_type[t]) - cap[t])

    def free(t: str) -> int:
        return max(0, cap[t] - len(by_type[t]))

    std_over = overflow("standard")
    n_up = min(std_over, free("premium"))
    # the most walkable overflow guests are walked, the next ones are upgraded
    n_walk_std = std_over - n_up
    walked += by_type["standard"][:n_walk_std]
    for b in by_type["standard"][n_walk_std : n_walk_std + n_up]:
        b.seated_type = "premium"
    # premium overflow has no free premium room by definition: it walks (no downgrade)
    walked += by_type["premium"][: overflow("premium")]

    comp = comp_rate(cfg, seed, night, night)
    walked_ids = []
    for b in walked:
        b.walked_nights.append(night)
        state.books[(night, b.room_type)] -= 1
        b.seated_type = None
        walked_ids.append(b.id)
        state.post("walk_costs", comp + cfg.walk_package)
    walked_set = set(walked_ids)
    seated = [b for b in guests if b.id not in walked_set]
    occupied = {t: sum(1 for b in seated if b.seated_type == t) for t in cfg.rooms}
    return {
        "upgraded": n_up,
        "walked": len(walked_ids),
        "walked_ids": walked_ids,
        "seated_ids": [b.id for b in seated],
        "occupied": occupied,
    }
