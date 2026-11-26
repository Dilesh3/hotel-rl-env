"""Pydantic argument models, one per tool; field descriptions become the JSON schema.

The models check shapes and types only. Every value rule (night ranges, bounds, overlaps) lives in
the simulation's decisions, which report one error per batch entry, so a batch is judged as a
whole and the bounds the agent sees are the scenario's own.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from hotel_rl_env.sim.labour import FTE_TEXT


def _plain_number(v: object) -> object:
    """Let only real JSON numbers through: pydantic's lax mode would turn `true` into 1 and "120"
    into 120.0, which the simulation's own checks reject on purpose."""
    if isinstance(v, bool | str | bytes):
        raise ValueError(f"must be a number, not {type(v).__name__} {v!r}")
    return v


# Whole numbers: strict (no bools, strings or floats such as 3.0).
Int = Annotated[int, Field(strict=True)]
# Rupee amounts: an int or a float (models often send 120 for 120.0), never a bool or string.
Number = Annotated[float, BeforeValidator(_plain_number)]


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


_FROM = "First night of the range (a day number; inclusive)."
_TO = "Last night of the range (a day number; inclusive)."


class NoArgs(_Args):
    pass


class GetForecastArgs(_Args):
    from_night: Int | None = Field(None, description=_FROM + " Default: today.")
    to_night: Int | None = Field(
        None, description=_TO + " Default: from_night + 13 (clipped to the season)."
    )


class GetPerformanceArgs(_Args):
    days: Int = Field(7, description="How many of the most recent closed nights to show (>= 1).")


class PriceChange(_Args):
    from_night: Int = Field(description=_FROM)
    to_night: Int = Field(description=_TO)
    bar: Number = Field(
        description="Best available rate (standard room) in rupees, before GST, for each of "
        "these nights; premium = BAR + the premium differential. Within the BAR bounds in the "
        "hotel facts."
    )


class SetPricesArgs(_Args):
    changes: list[PriceChange] = Field(
        description="Night ranges with their BAR; ranges must not overlap. All or nothing: one "
        "bad entry rejects the whole batch."
    )


class OverbookChange(_Args):
    from_night: Int = Field(description=_FROM)
    to_night: Int = Field(description=_TO)
    rooms: Int = Field(
        description="Hotel-wide rooms that may be sold beyond the rooms in service on each of "
        "these nights (0 up to the cap in the hotel facts)."
    )


class SetOverbookingArgs(_Args):
    changes: list[OverbookChange] = Field(
        description="Night ranges with their overbooking limit; ranges must not overlap. All or "
        "nothing: one bad entry rejects the whole batch."
    )


class SetHeadcountArgs(_Args):
    department: Literal["housekeeping", "front_desk", "maintenance"] = Field(
        description="The department."
    )
    approved: Int = Field(
        description=f"Approved headcount in FTE ({FTE_TEXT}); a standing target that HR fills "
        "and backfills."
    )


class SetMarketingBudgetArgs(_Args):
    daily_amount: Number = Field(
        description="Daily marketing budget in rupees (0 up to the cap in the hotel facts), "
        "spent every day from today on."
    )


class RespondToEventArgs(_Args):
    event_id: str = Field(description="Inbox item id, e.g. 'E3'.")
    option: str = Field(description="One of the options read_inbox lists for that item.")
    amount: Number | None = Field(
        None,
        description="Rupees, only for 'refund' (the refund) and 'counter' (the counter rate "
        "per room-night, above the offered rate).",
    )
