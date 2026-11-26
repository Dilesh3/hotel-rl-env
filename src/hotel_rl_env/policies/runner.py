"""`run_policy`: one full episode of a policy, optionally written as a trajectory."""

from __future__ import annotations

from hotel_rl_env.config import config_hash, portable_source
from hotel_rl_env.env import DEFAULT_TOOL_CAP, HotelEnv
from hotel_rl_env.episode import EpisodeResult
from hotel_rl_env.policies.base import Policy
from hotel_rl_env.trajectory import (
    TrajectoryWriter,
    day_end_record,
    episode_end_record,
    meta_record,
    step_record,
)


def run_policy(
    policy: Policy,
    scenario: str,
    seed: int,
    writer: TrajectoryWriter | None = None,
    max_tool_calls_per_day: int = DEFAULT_TOOL_CAP,
) -> EpisodeResult:
    """Run one full episode of `policy` and return its result."""
    name = policy.name
    env = HotelEnv(scenario, max_tool_calls_per_day=max_tool_calls_per_day)
    obs, _ = env.reset(seed)
    if writer is not None:
        writer.write(
            meta_record(  # the chat env's fields, so replay and scoring rebuild this env
                env.cfg.name,
                seed,
                name,
                "baseline",
                source="baseline",
                scenario_source=portable_source(scenario),
                config_hash=config_hash(env.cfg),  # replay and scoring refuse an edited scenario
                max_tool_calls_per_day=env.max_tool_calls_per_day,
            )
        )
    done = False
    while not done:
        action = policy.act(obs, env)
        day = env.sim.state.day
        obs, reward, done, _, info = env.step(action)
        if writer is None:
            continue
        is_dict = isinstance(action, dict)
        writer.write(
            step_record(
                day=day,
                tool=action.get("tool") if is_dict else None,
                args=action.get("args", {}) if is_dict else None,
                obs_kind=obs.kind,
                obs_text=obs.text,
                reward=reward,
                invalid=info["invalid_action"],
            )
        )
        if env.sim.state.day != day:  # the day ended (end_day or the cap)
            writer.write(day_end_record(env, day))
    result = EpisodeResult.from_env(env, name, scenario, seed)
    if writer is not None:
        writer.write(episode_end_record(result))
    return result
