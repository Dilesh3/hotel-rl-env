"""`EpisodeResult`: the outcome of one finished episode, whoever played it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hotel_rl_env.env import HotelEnv


@dataclass(frozen=True)
class EpisodeResult:
    policy: str
    scenario: str
    seed: int
    raw: float
    profit: float
    terminal_value: float
    diagnostics: dict = field(default_factory=dict)

    @classmethod
    def from_env(
        cls, env: HotelEnv, policy: str, scenario: str, seed: int, **extra_diagnostics: object
    ) -> EpisodeResult:
        """The result of the episode `env` just finished."""
        score = env.score()
        return cls(
            policy=policy,
            scenario=scenario,
            seed=seed,
            raw=score["raw"],
            profit=score["profit"],
            terminal_value=score["terminal_value"],
            diagnostics={**env.diagnostics(), **extra_diagnostics},
        )

    @classmethod
    def from_record(cls, meta: dict, end: dict) -> EpisodeResult:
        """The result stored in a trajectory's meta and (complete) episode_end records."""
        return cls(
            policy=str(meta.get("model")),
            scenario=meta["scenario"],
            seed=meta["seed"],
            raw=end["raw"],
            profit=end.get("profit") or 0.0,
            terminal_value=end.get("terminal_value") or 0.0,
        )
