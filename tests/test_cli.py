"""CLI tests. No network: `run` uses a ScriptedBackend via the backend factory."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from hotel_rl_env import cli
from hotel_rl_env.chat.types import AssistantTurn, ToolCall
from hotel_rl_env.config import SIM_VERSION, _scenario_dir, load_scenario
from hotel_rl_env.llm.scripted import ScriptedBackend
from hotel_rl_env.policies import HeuristicPolicy, run_policy
from hotel_rl_env.scoring import baseline_results, normalise
from hotel_rl_env.trajectory import TrajectoryWriter, read_trajectory


def _end_day_turn(i: int) -> AssistantTurn:
    return AssistantTurn(
        content="",
        reasoning="r",
        tool_calls=[ToolCall(id=f"c{i}", name="end_day", arguments="{}")],
    )


def test_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for sub in ("list-scenarios", "baseline", "run", "score"):
        assert sub in out


def test_module_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "hotel_rl_env", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "baseline" in proc.stdout


def test_no_subcommand_prints_usage(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 2
    assert "usage" in capsys.readouterr().err.lower()


def test_list_scenarios(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["list-scenarios"]) == 0
    out = capsys.readouterr().out
    assert "goa_boutique_offseason" in out and "nagpur_aging_property" in out
    assert "[held-out]" not in out
    assert "gen:<template>:<seed>" in out  # generated training variants
    assert cli.main(["list-scenarios", "--all"]) == 0
    out = capsys.readouterr().out
    assert "goa_boutique_offseason" in out  # the held-out files are kept out of the repository


def test_unknown_scenario_name_exits_listing_the_names(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["baseline", "--scenario", "city_conference", "--seed", "0"]) != 0
    assert "delhi_city_conference" in capsys.readouterr().err


def test_baseline_table_all(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["baseline", "--scenario", "goa_boutique_offseason", "--seed", "0"]) == 0
    out = capsys.readouterr().out
    b = baseline_results("goa_boutique_offseason", 0)
    for header in (
        "policy",
        "raw",
        "profit",
        "terminal",
        "adr",
        "walked",
        "occupancy",
        "normalised",
    ):
        assert header in out.lower()
    for name in ("do_nothing", "heuristic", "oracle"):
        assert name in out
    assert f"{b['heuristic'].raw:,.0f}" in out
    unclipped, _ = normalise(b["heuristic"].raw, b["do_nothing"].raw, b["oracle"].raw)
    assert f"{unclipped:.3f}" in out


def test_baseline_single_policy_and_out(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    out_path = tmp_path / "b.json"
    argv = ["baseline", "--scenario", "goa_boutique_offseason", "--seed", "0"]
    assert cli.main([*argv, "--policy", "heuristic", "--out", str(out_path)]) == 0
    out = capsys.readouterr().out
    assert "heuristic" in out and "oracle" not in out.split("\n", 2)[-1]
    data = json.loads(out_path.read_text())
    assert data["scenario"] == "goa_boutique_offseason" and data["seed"] == 0
    assert [r["policy"] for r in data["results"]] == ["heuristic"]
    assert (
        data["results"][0]["raw"] == baseline_results("goa_boutique_offseason", 0)["heuristic"].raw
    )


def test_a_scenario_that_does_not_load_is_a_clean_error(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """A YAML that fails validation exits 2 with a message, like an unknown scenario."""
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nhorizon_days: -3\n")
    assert cli.main(["baseline", "--scenario", str(bad), "--seed", "0"]) == 2
    assert "does not load" in capsys.readouterr().err


def test_baseline_unknown_scenario(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["baseline", "--scenario", "nope", "--seed", "0"]) == 2
    assert "unknown scenario" in capsys.readouterr().err


def test_score_recomputes_null_normalised(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = tmp_path / "h.jsonl"
    with TrajectoryWriter(path) as w:
        result = run_policy(HeuristicPolicy(), "goa_boutique_offseason", 0, writer=w)
    assert read_trajectory(path)[-1]["normalised"] is None
    assert cli.main(["score", "--trajectory", str(path)]) == 0
    data = json.loads(capsys.readouterr().out)
    b = baseline_results("goa_boutique_offseason", 0)
    unclipped, clipped = normalise(result.raw, b["do_nothing"].raw, b["oracle"].raw)
    assert data["raw"] == result.raw
    assert data["normalised"] == pytest.approx(unclipped)
    assert data["normalised_clipped"] == pytest.approx(clipped)
    assert data["baselines"]["oracle"] == b["oracle"].raw
    assert data["recomputed"] is True


def test_score_says_when_it_cannot_check_the_config(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Re-scoring a trajectory from before configs were hashed still works, but says it was
    scored against the scenario as it loads now (it said nothing)."""
    path = tmp_path / "h.jsonl"
    with TrajectoryWriter(path) as w:
        run_policy(HeuristicPolicy(), "goa_boutique_offseason", 0, writer=w)
    recs = read_trajectory(path)
    del recs[0]["config_hash"]
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert cli.main(["score", "--trajectory", str(path)]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["recomputed"] is True
    assert captured.err.startswith("note: the trajectory records no config hash")  # not an error


def test_a_baseline_trajectory_records_its_cap_and_source() -> None:
    """run_policy's meta carries the tool cap and a portable source, as the chat env's does, so a
    re-score uses the baselines at the cap it ran under (it used the default cap's)."""
    from hotel_rl_env.scoring import score_record

    w = TrajectoryWriter(None)
    run_policy(HeuristicPolicy(), "goa_boutique_offseason", 0, writer=w, max_tool_calls_per_day=2)
    meta, end = w.records[0], w.records[-1]
    assert meta["max_tool_calls_per_day"] == 2
    assert meta["scenario_source"] == "goa_boutique_offseason"
    capped = baseline_results("goa_boutique_offseason", 0, max_tool_calls_per_day=2)
    assert score_record(meta, end)["baselines"]["heuristic"] == capped["heuristic"].raw


def test_score_missing_episode_end(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    path = tmp_path / "partial.jsonl"
    path.write_text(json.dumps({"type": "meta", "scenario": "goa_boutique_offseason"}) + "\n")
    assert cli.main(["score", "--trajectory", str(path)]) == 1
    assert "episode_end" in capsys.readouterr().err


def test_run_args_parse() -> None:
    ns = cli.build_parser().parse_args(
        ["run", "--scenario", "delhi_city_conference", "--seed", "3", "--backend", "openai"]
        + ["--model", "my-model"]
    )
    assert cli.model_name(ns) == "my-model" and ns.max_tool_calls_per_day == 15
    assert ns.base_url == "http://localhost:8000/v1" and ns.no_baselines is False
    ns = cli.build_parser().parse_args(
        ["run", "--scenario", "x", "--seed", "0", "--backend", "anthropic"]
    )
    assert cli.model_name(ns) == "claude-opus-5-5"
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(
            ["run", "--scenario", "x", "--seed", "0", "--backend", "scripted"]
        )


def test_run_backend_flags_pass_through() -> None:
    """--request-timeout (default 600 s) reaches the OpenAI-compatible backend."""
    from hotel_rl_env.llm.openai_backend import OpenAICompatBackend

    base = ["run", "--scenario", "x", "--seed", "0", "--backend", "openai", "--model", "m"]
    be = cli.make_backend(cli.build_parser().parse_args(base))
    assert isinstance(be, OpenAICompatBackend)
    assert be.timeout == 600 and be.extra_body is None
    be = cli.make_backend(cli.build_parser().parse_args([*base, "--request-timeout", "900"]))
    assert isinstance(be, OpenAICompatBackend)
    assert be.timeout == 900


def test_run_openai_requires_a_model(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["run", "--scenario", "goa_boutique_offseason", "--seed", "0", "--backend", "openai"]
    assert cli.main(argv) == 2
    assert "--model is required" in capsys.readouterr().err


class _DeadBackend(ScriptedBackend):
    def complete(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        raise ConnectionError("server down")


def test_run_dead_backend_aborts_and_score_flags_it(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hotel_rl_env.llm import runner

    monkeypatch.setattr(runner.time, "sleep", lambda s: None)
    monkeypatch.setattr(cli, "make_backend", lambda args: _DeadBackend([]))
    out_path = tmp_path / "dead.jsonl"
    argv = [
        "run",
        "--scenario",
        "goa_boutique_offseason",
        "--seed",
        "0",
        "--backend",
        "openai",
        "--model",
        "m",
    ]
    assert cli.main([*argv, "--out", str(out_path)]) == cli.EXIT_ABORTED
    cap = capsys.readouterr()
    assert "ABORTED" in cap.err and "backend error" in cap.err.lower()
    end = read_trajectory(out_path)[-1]
    assert end["type"] == "episode_end" and end["aborted"] is True and end["normalised"] is None
    assert cli.main(["score", "--trajectory", str(out_path)]) == cli.EXIT_ABORTED
    cap = capsys.readouterr()
    data = json.loads(cap.out)
    assert data["aborted"] is True and data["normalised"] is None and data["recomputed"] is False
    assert "ABORTED" in cap.err


def test_run_warns_on_backend_errors(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hotel_rl_env.llm import runner

    class Flaky(ScriptedBackend):
        def complete(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
            self.calls.append(messages)
            if len(self.calls) <= 3:  # day 0 fails all its attempts
                raise ConnectionError("blip")
            return _end_day_turn(len(self.calls))

    monkeypatch.setattr(runner.time, "sleep", lambda s: None)
    monkeypatch.setattr(cli, "make_backend", lambda args: Flaky([]))
    argv = [
        "run",
        "--scenario",
        "goa_boutique_offseason",
        "--seed",
        "0",
        "--backend",
        "openai",
        "--model",
        "m",
    ]
    assert cli.main([*argv, "--out", str(tmp_path / "f.jsonl"), "--no-baselines"]) == 0
    err = capsys.readouterr().err
    assert "warning" in err.lower() and "1 backend error" in err.lower()


def test_default_out_path_sanitises_model() -> None:
    p = cli.default_run_path("delhi_city_conference", 3, "qwen3:4b/x", stamp="20261111-010203")
    assert p == Path("runs/delhi_city_conference-s3-qwen3_4b_x-20261111-010203.jsonl")


def test_run_scripted_episode(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = load_scenario("goa_boutique_offseason").horizon_days
    backend = ScriptedBackend([_end_day_turn(i) for i in range(h)])
    monkeypatch.setattr(cli, "make_backend", lambda args: backend)
    out_path = tmp_path / "run.jsonl"
    argv = [
        "run",
        "--scenario",
        "goa_boutique_offseason",
        "--seed",
        "0",
        "--backend",
        "openai",
        "--model",
        "m",
    ]
    assert cli.main([*argv, "--out", str(out_path)]) == 0
    out = capsys.readouterr().out
    assert "day 1/" in out and f"day {h}/{h}" in out
    final = json.loads(out[out.index("{") :])
    recs = read_trajectory(out_path)
    assert recs[0]["type"] == "meta" and recs[-1]["type"] == "episode_end"
    b = baseline_results("goa_boutique_offseason", 0)
    assert final["raw"] == pytest.approx(b["do_nothing"].raw)  # end_day only == do-nothing
    assert final["normalised"] == pytest.approx(0.0)
    assert final["trajectory"] == str(out_path)


def test_run_keyboard_interrupt_keeps_partial_trajectory(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Interrupting(ScriptedBackend):
        def complete(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
            if len(self.calls) == 3:
                raise KeyboardInterrupt
            return super().complete(messages, tools)

    monkeypatch.setattr(cli, "make_backend", lambda args: Interrupting([_end_day_turn(0)] * 5))
    out_path = tmp_path / "run.jsonl"
    argv = [
        "run",
        "--scenario",
        "goa_boutique_offseason",
        "--seed",
        "0",
        "--backend",
        "openai",
        "--model",
        "m",
    ]
    assert cli.main([*argv, "--out", str(out_path), "--no-baselines"]) == 130
    assert "interrupted" in capsys.readouterr().err.lower()
    recs = read_trajectory(out_path)
    assert recs[0]["type"] == "meta"
    assert [r["day"] for r in recs if r["type"] == "day_end"] == [0, 1, 2]


def test_run_custom_yaml_scored_against_its_own_baselines(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tweaked YAML that keeps a built-in name must not be scored against the built-in."""
    data = yaml.safe_load((_scenario_dir() / "goa_boutique_offseason.yaml").read_text())
    data["horizon_days"] = 5  # name stays "goa_boutique_offseason"
    data["season"] = [[0, 4, 0.85]]
    data["shocks"] = []  # the festival lies beyond the 5-day season
    data["citywides"] = []
    yml = tmp_path / "custom.yaml"
    yml.write_text(yaml.safe_dump(data))
    monkeypatch.setattr(
        cli, "make_backend", lambda args: ScriptedBackend([_end_day_turn(i) for i in range(5)])
    )
    out_path = tmp_path / "run.jsonl"
    argv = ["run", "--scenario", str(yml), "--seed", "0", "--backend", "openai", "--model", "m"]
    assert cli.main([*argv, "--out", str(out_path)]) == 0
    recs = read_trajectory(out_path)
    meta, end = recs[0], recs[-1]
    assert meta["scenario_source"] == str(yml)
    own = baseline_results(str(yml), 0)
    builtin = baseline_results("goa_boutique_offseason", 0)
    assert own["oracle"].raw != builtin["oracle"].raw
    assert end["baselines"] == {k: v.raw for k, v in own.items()}
    unclipped, _ = normalise(end["raw"], own["do_nothing"].raw, own["oracle"].raw)
    assert end["normalised"] == pytest.approx(unclipped)
    capsys.readouterr()
    end["normalised"] = None  # force `score` to recompute from meta.scenario_source
    out_path.write_text("".join(json.dumps(r) + "\n" for r in [*recs[:-1], end]))
    assert cli.main(["score", "--trajectory", str(out_path)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["recomputed"] is True
    assert data["normalised"] == pytest.approx(unclipped)


def test_score_truncated_trajectory_exits_1(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = tmp_path / "cut.jsonl"
    path.write_text(
        json.dumps({"type": "meta", "scenario": "goa_boutique_offseason"}) + '\n{"type": "st'
    )
    assert cli.main(["score", "--trajectory", str(path)]) == 1
    assert "episode_end" in capsys.readouterr().err


def test_score_refuses_score_error(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    path = tmp_path / "mismatch.jsonl"
    meta = {
        "type": "meta",
        "scenario": "goa_boutique_offseason",
        "seed": 0,
        "model": "m",
        "sim_version": SIM_VERSION,
    }
    end = {
        "type": "episode_end",
        "raw": 123.0,
        "normalised": None,
        "normalised_clipped": None,
        "baselines": None,
        "score_error": "env config does not match scenario source",
    }
    path.write_text(json.dumps(meta) + "\n" + json.dumps(end) + "\n")
    assert cli.main(["score", "--trajectory", str(path)]) == 1
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["recomputed"] is False and data["normalised"] is None
    assert data["score_error"] == end["score_error"]
    assert "does not match" in captured.err


# --------------------------------------------------------------------------- view


def _embedded(path: Path) -> dict:
    import re

    m = re.search(
        r'<script type="application/json" id="bundle">(.*?)</script>',
        path.read_text(encoding="utf-8"),
        re.S,
    )
    assert m is not None
    return json.loads(m.group(1))


@pytest.fixture(scope="module")
def heuristic_traj(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("view") / "h.jsonl"
    with TrajectoryWriter(path) as w:
        run_policy(HeuristicPolicy(), "goa_boutique_offseason", 0, writer=w)
    return path


def test_view_writes_page_with_baselines(
    heuristic_traj: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["view", "--trajectory", str(heuristic_traj)]) == 0
    out = heuristic_traj.with_suffix(".html")
    assert out.exists()
    assert f"wrote {out}" in capsys.readouterr().out
    baselines = _embedded(out)["score"]["baselines"]
    assert {"do_nothing", "heuristic", "oracle"} <= set(baselines)


def test_view_no_baselines_flag(heuristic_traj: Path, tmp_path: Path) -> None:
    out = tmp_path / "o.html"
    argv = ["view", "--trajectory", str(heuristic_traj), "--out", str(out), "--no-baselines"]
    assert cli.main(argv) == 0
    assert _embedded(out)["score"]["baselines"] is None


def test_view_mismatch_exits_1_with_hint_then_log_only_works(
    heuristic_traj: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lines = heuristic_traj.read_text().splitlines()
    for i, line in enumerate(lines):
        rec = json.loads(line)
        if rec.get("type") == "step":
            rec["reward"] = rec["reward"] + 123.0
            lines[i] = json.dumps(rec)
            break
    bad = tmp_path / "bad.jsonl"
    bad.write_text("\n".join(lines) + "\n")
    capsys.readouterr()
    assert cli.main(["view", "--trajectory", str(bad), "--no-baselines"]) == 1
    assert "--log-only" in capsys.readouterr().err
    assert cli.main(["view", "--trajectory", str(bad), "--log-only"]) == 0
    assert bad.with_suffix(".html").exists()


def test_view_missing_file_exits_2(tmp_path: Path) -> None:
    assert cli.main(["view", "--trajectory", str(tmp_path / "nope.jsonl")]) == 2


def _write_records(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def test_view_unknown_scenario_exits_1_with_hint(
    heuristic_traj: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    recs = read_trajectory(heuristic_traj)
    recs[0] = {**recs[0], "scenario": "no_such_scenario", "scenario_source": None}
    bad = _write_records(tmp_path / "unknown.jsonl", recs)
    capsys.readouterr()
    assert cli.main(["view", "--trajectory", str(bad), "--no-baselines"]) == 1
    err = capsys.readouterr().err
    assert "no_such_scenario" in err and "--log-only" in err


def test_view_malformed_step_exits_1_with_hint(
    heuristic_traj: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    recs = read_trajectory(heuristic_traj)
    del next(r for r in recs if r["type"] == "step")["obs_text"]
    bad = _write_records(tmp_path / "malformed.jsonl", recs)
    capsys.readouterr()
    assert cli.main(["view", "--trajectory", str(bad), "--no-baselines"]) == 1
    err = capsys.readouterr().err
    assert "obs_text" in err and "--log-only" in err


def test_view_mismatch_fails_before_computing_baselines(
    heuristic_traj: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hotel_rl_env.viewer import page

    recs = read_trajectory(heuristic_traj)
    next(r for r in recs if r["type"] == "step")["reward"] += 1.0
    bad = _write_records(tmp_path / "mismatch.jsonl", recs)
    calls: list[int] = []
    monkeypatch.setattr(page, "fill_baselines", lambda records: calls.append(1))
    assert cli.main(["view", "--trajectory", str(bad)]) == 1
    assert calls == []


def test_fill_baselines_only_scores_finished_unscored_runs(heuristic_traj: Path) -> None:
    from hotel_rl_env.viewer.page import fill_baselines

    recs = read_trajectory(heuristic_traj)
    meta, end = recs[0], recs[-1]
    assert end["type"] == "episode_end"
    assert fill_baselines([meta, {**end, "aborted": True}]) is None
    assert fill_baselines([meta, {**end, "score_error": "baselines refused"}]) is None
    assert fill_baselines([meta, {**end, "baselines": {"oracle": 1.0}}]) is None
    assert fill_baselines(recs[:-1]) is None


def test_play_subcommands_run_a_season(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d = str(tmp_path / "season")
    assert cli.main(["play", "new", d, "goa_boutique_offseason", "3", "--label", "t"]) == 0
    assert cli.main(["play", "day", d]) == 0
    assert "=== SYSTEM ===" in capsys.readouterr().out
    assert cli.main(["play", "tools", d]) == 0
    assert "write_note" in capsys.readouterr().out
    assert cli.main(["play", "step", d, "{not json"]) == 1  # nothing happened
    assert cli.main(["play", "score", d]) == 1  # not finished
    capsys.readouterr()
    for _ in range(load_scenario("goa_boutique_offseason").horizon_days):
        assert cli.main(["play", "step", d, '{"tool": "end_day", "args": {}}']) == 0
    assert "SEASON OVER" in capsys.readouterr().out
    assert cli.main(["play", "score", d]) == 0
    assert "normalised" in json.loads(capsys.readouterr().out)
    recs = read_trajectory(tmp_path / "season" / "trajectory.jsonl")
    assert recs[0]["model"] == "t" and recs[-1]["type"] == "episode_end"


def test_play_without_a_season_fails_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["play", "day", str(tmp_path / "missing")]) == 1
    assert "holds no season" in capsys.readouterr().err


def test_score_refuses_old_sim_version(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "older.jsonl"
    shutil.copy(Path("tests/fixtures/old-sim-version.jsonl"), path)
    assert cli.main(["score", "--trajectory", str(path)]) == 1
    assert "sim version 1" in capsys.readouterr().err


def test_score_exits_aborted_even_for_another_sim_version(tmp_path, capsys):
    """An aborted episode has no score in any sim version: exit 3, not the version error's 1."""
    path = tmp_path / "old.jsonl"
    meta = {"type": "meta", "scenario": "goa_boutique_offseason", "seed": 0, "sim_version": 1}
    end = {
        "type": "episode_end",
        "aborted": True,
        "abort_reason": "dead backend",
        "raw": None,
        "normalised": None,
        "normalised_clipped": None,
        "baselines": None,
    }
    path.write_text("\n".join(json.dumps(r) for r in (meta, end)) + "\n")
    assert cli.main(["score", "--trajectory", str(path)]) == cli.EXIT_ABORTED


def test_malformed_generated_name_exits_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["baseline", "--scenario", "gen:goa_boutique_offseason:x", "--seed", "0"]) == 2
    assert "gen:<template>:<seed>" in capsys.readouterr().err


def test_run_path_of_a_generated_scenario_has_no_colon() -> None:
    p = cli.default_run_path("gen:goa_boutique_offseason:4", 0, "m", stamp="20261118-000000")
    assert ":" not in p.name and p.name.startswith("gen_goa_boutique_offseason_4-s0-m-")


def test_score_refuses_a_changed_config(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """Re-scoring a trajectory whose scenario no longer loads as the config it ran on is an error
    (exit 1, `score_error` in the output), not a crash or a wrong score."""
    path = tmp_path / "t.jsonl"
    meta = {
        "type": "meta",
        "scenario": "goa_boutique_offseason",
        "seed": 0,
        "sim_version": SIM_VERSION,
        "config_hash": "0" * 16,
    }
    end = {"type": "episode_end", "raw": 1.0, "profit": 1.0, "terminal_value": 0.0}
    end |= {"normalised": None, "normalised_clipped": None, "baselines": None}
    path.write_text(json.dumps(meta) + "\n" + json.dumps(end) + "\n")
    assert cli.main(["score", "--trajectory", str(path)]) == 1
    assert "config" in json.loads(capsys.readouterr().out)["score_error"]
