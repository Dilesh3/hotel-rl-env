"""The tool layer's shared types: a tool's spec, its result and its error."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

if TYPE_CHECKING:
    from hotel_rl_env.sim.engine import Simulation


class ToolError(Exception):
    """A rejected tool call. The message is shown to the agent."""


@dataclass(frozen=True)
class ToolResult:
    text: str
    data: dict


def ok(text: str, **data: object) -> ToolResult:
    """The result of an accepted decision: the text, echoed in `data` with the decision's values."""
    return ToolResult(text, {"ok": True, "message": text, **data})


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    kind: Literal["lookup", "decision", "control"]
    # Receives the validated instance of `args_model` (dispatch guarantees the pairing), so the
    # argument is typed loosely. None for end_day, which HotelEnv.step runs itself.
    handler: Callable[[Simulation, Any], ToolResult] | None
