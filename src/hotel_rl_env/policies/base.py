"""The policy protocol, the action helper, and the do-nothing baseline."""

from __future__ import annotations

from typing import Protocol

from hotel_rl_env.env import HotelEnv, Observation


class Policy(Protocol):
    """Anything that picks the next action from an observation (baselines and LLM agents)."""

    name: str

    def act(self, obs: Observation, env: HotelEnv) -> dict:
        """Return the next action, `{"tool": <name>, "args": {...}}`."""
        ...


def action(tool: str, **args: object) -> dict:
    """An action: `action("set_marketing_budget", daily_amount=150)`."""
    return {"tool": tool, "args": args}


class DoNothingPolicy:
    """Calls `end_day` every day: the score's zero point."""

    name = "do_nothing"

    def act(self, obs: Observation, env: HotelEnv) -> dict:
        return action("end_day")
