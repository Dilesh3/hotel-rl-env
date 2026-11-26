"""JSONL trajectory writer."""

from __future__ import annotations

from pathlib import Path

import pytest

from hotel_rl_env.chat.types import AssistantTurn, ToolCall
from hotel_rl_env.config import SIM_VERSION, load_scenario
from hotel_rl_env.env import HotelEnv
from hotel_rl_env.llm.runner import LLMAgent
from hotel_rl_env.llm.scripted import ScriptedBackend
from hotel_rl_env.policies import DoNothingPolicy, HeuristicPolicy, run_policy
from hotel_rl_env.trajectory import TrajectoryWriter, read_trajectory, sim_version


def _end_day_turn() -> AssistantTurn:
    call = ToolCall(id="c0", name="end_day", arguments="{}")
    return AssistantTurn(content="", reasoning="", tool_calls=[call], usage={}, raw={})


def test_run_policy_meta_has_source() -> None:
    with TrajectoryWriter(None) as w:
        run_policy(DoNothingPolicy(), "goa_boutique_offseason", 0, writer=w)
    assert w.records[0]["source"] == "baseline"


def test_llm_runner_meta_has_source() -> None:
    cfg = load_scenario("goa_boutique_offseason").model_copy(update={"horizon_days": 3})
    env = HotelEnv(cfg, max_tool_calls_per_day=15)
    be = ScriptedBackend([_end_day_turn() for _ in range(3)])
    writer = TrajectoryWriter(None)
    LLMAgent(be).run_episode(env, seed=0, writer=writer, compute_baselines=False)
    assert writer.records[0]["source"] == "llm"


def test_trajectory_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    recs = [{"type": "meta", "seed": 1}, {"type": "step", "reward": 1.5, "args": {"b": 2, "a": 1}}]
    with TrajectoryWriter(path) as w:
        for r in recs:
            w.write(r)
    assert read_trajectory(path) == recs
    lines = path.read_text().splitlines()
    assert lines[1].index('"a"') < lines[1].index('"b"')  # sort_keys


def test_trajectory_in_memory() -> None:
    with TrajectoryWriter(None) as w:
        w.write({"type": "meta"})
    assert w.records == [{"type": "meta"}]


def test_run_policy_writes_spec_records(tmp_path: Path) -> None:
    path = tmp_path / "h.jsonl"
    with TrajectoryWriter(path) as w:
        res = run_policy(HeuristicPolicy(), "goa_boutique_offseason", 0, writer=w)
    recs = read_trajectory(path)
    assert recs[0]["type"] == "meta"
    assert recs[0]["scenario"] == "goa_boutique_offseason" and recs[0]["seed"] == 0
    assert recs[-1]["type"] == "episode_end"
    assert recs[-1]["raw"] == res.raw
    steps = [r for r in recs if r["type"] == "step"]
    days = [r for r in recs if r["type"] == "day_end"]
    assert len(days) == load_scenario("goa_boutique_offseason").horizon_days
    step_keys = {"day", "tool", "args", "obs_kind", "obs_text", "reward", "invalid"}
    assert step_keys | {"reasoning", "content", "latency_s", "usage"} <= set(steps[0])
    assert sum(s["reward"] for s in steps) == pytest.approx(res.raw)


def test_trajectory_in_memory_copies() -> None:
    rec = {"type": "step", "args": {"a": 1}}
    with TrajectoryWriter(None) as w:
        w.write(rec)
    rec["args"]["a"] = 2
    assert w.records == [{"type": "step", "args": {"a": 1}}]


def test_read_trajectory_skips_truncated_final_line(tmp_path: Path) -> None:
    p = tmp_path / "t.jsonl"
    p.write_text('{"type": "meta"}\n{"type": "step", "day": 0}\n{"type": "st')
    assert [r["type"] for r in read_trajectory(p)] == ["meta", "step"]
    p.write_text('{"type": "meta"}\n{"type": "st\n{"type": "step"}\n')
    with pytest.raises(ValueError):
        read_trajectory(p)  # only a broken *final* line is tolerated


def test_meta_records_sim_version(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    with TrajectoryWriter(path) as w:
        run_policy(DoNothingPolicy(), "goa_boutique_offseason", 0, writer=w)
    recs = read_trajectory(path)
    assert recs[0]["sim_version"] == SIM_VERSION == 3


def test_sim_version_defaults_to_1_for_old_meta() -> None:
    assert sim_version({"type": "meta"}) == 1


def test_trajectory_writer_rejects_nan(tmp_path: Path) -> None:
    """A trajectory file is standard JSON: NaN and Infinity would blank the viewer's page."""
    with TrajectoryWriter(tmp_path / "t.jsonl") as w, pytest.raises(ValueError):
        w.write({"type": "step", "reward": float("nan")})
