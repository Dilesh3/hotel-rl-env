"""The play harness: it reproduces the runner's daily context exactly, and records `why`, notes,
the plan and the source for the trajectory viewer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from hotel_rl_env import play
from hotel_rl_env.chat.context import build_day_messages
from hotel_rl_env.chat.memory import MAX_MEMORY_READS_PER_DAY, MEMORY_READS_USED, Memory
from hotel_rl_env.chat.prompt import system_prompt
from hotel_rl_env.config import _scenario_dir, config_hash, load_scenario
from hotel_rl_env.env import HotelEnv
from hotel_rl_env.trajectory import read_trajectory

SCEN, SEED = "goa_boutique_offseason", 3
END = '{"tool": "end_day", "args": {}}'


@pytest.fixture(autouse=True)
def fake_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    """`play score` is tested against a stub: the real baselines take seconds per season."""

    def fake(result, scenario, seed, max_tool_calls_per_day=15):
        return {"normalised": 0.5, "normalised_clipped": 0.5, "baselines": {}}

    monkeypatch.setattr(play.scoring, "score_episode", fake)


def _new(tmp_path: Path, capsys: pytest.CaptureFixture[str], *, short: bool = False) -> Path:
    """A new season of the test scenario; `short` plays its 3-day YAML (a whole season in a few
    replayed steps)."""
    d = tmp_path / "season"
    play.cmd_new(d, str(_short_yaml(tmp_path)) if short else SCEN, SEED, "test")
    capsys.readouterr()
    return d


def _day_text(msgs: list[dict]) -> str:
    return "=== SYSTEM ===\n" + msgs[0]["content"] + "\n\n=== USER ===\n" + msgs[1]["content"]


def test_play_day_prints_exactly_the_runners_day_messages(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = _new(tmp_path, capsys)
    play.cmd_day(d)
    day0 = capsys.readouterr().out
    assert day0.startswith("=== SYSTEM ===\n" + system_prompt())
    assert "Hotel facts:" in day0 and "Day 0 (" in day0
    actions = [
        {"tool": "write_note", "args": {"text": "hold prices", "slot": "plan"}},
        {
            "tool": "set_prices",
            "args": {"changes": [{"from_night": 2, "to_night": 6, "bar": 4950}]},
        },
        {"tool": "write_note", "args": {"text": "watch nights 2-6"}},
    ]
    for a in actions:
        assert play.cmd_step(d, json.dumps(a)) == 0
    out = capsys.readouterr().out
    assert out.startswith("Plan saved.\n") and "Noted.\n" in out
    play.cmd_day(d)  # mid-day: the morning context plus calls left
    mid = capsys.readouterr().out
    assert mid.startswith(day0.rstrip("\n")) and "[Left today: 14 decision calls" in mid
    play.cmd_step(d, END)
    play.cmd_step(d, '{"tool": "set_prices", "args": {"changes": "bad"}}')
    play.cmd_step(d, END)
    capsys.readouterr()

    # The same season driven directly: the runner's messages on the morning of day 2.
    env = HotelEnv(SCEN)
    env.reset(SEED)
    mem = Memory()
    mem.write(0, actions[0]["args"])
    env.step(actions[1])
    mem.write(0, actions[2]["args"])
    env.step({"tool": "end_day"})
    env.step({"tool": "set_prices", "args": {"changes": "bad"}})
    env.step({"tool": "end_day"})
    play.cmd_day(d)
    day2 = capsys.readouterr().out
    assert day2 == _day_text(build_day_messages(env, mem.notes, mem.plan)) + "\n"
    assert "Day 0: hold prices" in day2 and "Day 0: watch nights 2-6" in day2
    assert "Day 1: set_prices" in day2 and "REJECTED" in day2
    assert "[Left today" not in day2
    assert day2.count("Hotel facts:") == 1  # in the system prompt only


def test_play_logs_a_bad_note_and_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An invalid note is reported (exit 1) and kept in the log, so the trajectory records it as
    an invalid step, as the runner does."""
    d = _new(tmp_path, capsys)
    bad = {"tool": "write_note", "args": {"text": "x", "slot": "x"}}
    assert play.cmd_step(d, json.dumps(bad)) == 1
    assert "write_note needs" in capsys.readouterr().out
    assert json.loads((d / "actions.jsonl").read_text()) == bad


def test_play_records_why_notes_and_plan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = _new(tmp_path, capsys, short=True)
    play.cmd_step(d, '{"tool": "write_note", "args": {"text": "hold prices"}}')
    assert capsys.readouterr().out == "Noted.\n"
    play.cmd_step(d, '{"tool": "write_note", "args": {"text": "the plan", "slot": "plan"}}')
    play.cmd_step(d, '{"tool": "get_operations", "args": {}, "why": "test reason"}')
    for _ in range(3):
        play.cmd_step(d, END)
    capsys.readouterr()
    assert play.cmd_score(d) == 0
    recs = read_trajectory(d / "trajectory.jsonl")
    assert recs[0]["source"] == "play"
    steps = [r for r in recs if r["type"] == "step"]
    note = next(r for r in steps if r["tool"] == "write_note")
    assert note["obs_text"] == "Noted." and note["args"] == {"text": "hold prices", "slot": "note"}
    plan = [r for r in steps if r["tool"] == "write_note"][1]
    assert plan["obs_text"] == "Plan saved." and plan["args"]["slot"] == "plan"
    look = next(r for r in steps if r["tool"] == "get_operations")
    assert look["content"] == "test reason"
    ends = [r for r in recs if r["type"] == "day_end"]
    assert len(ends) == 3
    assert ends[0]["notes"] == ["Day 0: hold prices"] and ends[0]["plan"] == "Day 0: the plan"
    acts = [json.loads(x) for x in (d / "actions.jsonl").read_text().splitlines()]
    assert acts[0] == {"tool": "write_note", "args": {"text": "hold prices", "slot": "note"}}
    assert acts[2]["why"] == "test reason"
    assert recs[-1]["type"] == "episode_end" and recs[-1]["normalised"] == 0.5


def _play_season(tmp_path: Path, day0: list[str], day1: list[str]) -> list[dict]:
    """Play `day0` then end_day, `day1`, then end_day until the (3-day) season is over; return
    the scored trajectory's records."""
    d = tmp_path / "season"
    play.cmd_new(d, str(_short_yaml(tmp_path)), SEED, "test")
    for raw in [*day0, END, *day1]:
        play.cmd_step(d, raw)
    while not play._replay(*play._load(d)).done:
        play.cmd_step(d, END)
    play.cmd_score(d)
    return read_trajectory(d / "trajectory.jsonl")


def test_play_name_arguments_and_non_dict_actions_replay(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Actions the env accepts in another shape are recorded as the env read them (I1)."""
    recs = _play_season(
        tmp_path,
        [
            '{"name": "read_inbox", "arguments": {}}',
            "[1, 2]",
            '{"tool": "get_forecast", "args": {}}',
        ],
        ["[1, 2]"] * 15,  # 15 invalid calls reach the cap and end day 1
    )
    capsys.readouterr()
    steps = [r for r in recs if r["type"] == "step"]
    assert (steps[0]["tool"], steps[0]["args"]) == ("read_inbox", {})
    assert steps[1]["tool"] is None and steps[1]["invalid"] is True
    day1 = [s for s in steps if s["day"] == 1]
    assert len(day1) == 15 and "Tool-call limit reached" in day1[-1]["obs_text"]


def test_play_name_arguments_write_note_is_a_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    recs = _play_season(tmp_path, ['{"name": "write_note", "arguments": {"text": "hold"}}'], [])
    capsys.readouterr()
    note = next(r for r in recs if r["type"] == "step")
    assert (note["tool"], note["obs_text"]) == ("write_note", "Noted.")
    assert next(r for r in recs if r["type"] == "day_end")["notes"] == ["Day 0: hold"]


def test_play_step_reads_the_action_from_stdin(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`play step DIR -` reads the JSON from stdin, so a quoted heredoc carries a `why` with an
    apostrophe that would break a single-quoted shell argument; bad JSON says how."""
    import io

    from hotel_rl_env import cli

    d = _new(tmp_path, capsys)
    action = (
        '{"tool": "set_marketing_budget", "args": {"daily_amount": 50}, "why": "the GM\'s call"}'
    )
    monkeypatch.setattr("sys.stdin", io.StringIO(action))
    assert cli.main(["play", "step", str(d), "-"]) == 0
    assert json.loads((d / "actions.jsonl").read_text())["why"] == "the GM's call"
    assert play.cmd_step(d, "{'tool': end_day}") == 1
    assert "stdin" in capsys.readouterr().out


def test_play_records_the_versions_a_season_started_under(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`score` writes the trajectory later, possibly under newer text: the meta must carry the
    text version the agent actually played under, not the one current at scoring time."""
    d = _new(tmp_path, capsys, short=True)
    meta = json.loads((d / "meta.json").read_text())
    assert meta["sim_version"] == play.SIM_VERSION
    assert meta["text_version"] == play.TEXT_VERSION
    meta["text_version"] = play.TEXT_VERSION - 1  # started under the previous text
    (d / "meta.json").write_text(json.dumps(meta))
    for _ in range(3):
        play.cmd_step(d, END)
    assert play.cmd_score(d) == 0
    rec = read_trajectory(d / "trajectory.jsonl")[0]
    assert rec["text_version"] == play.TEXT_VERSION - 1


def test_play_refuses_a_season_from_another_sim_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The action log is replayed on the current simulation: other mechanics would silently
    rewrite the season's past, so every command refuses it."""
    d = _new(tmp_path, capsys)
    meta = json.loads((d / "meta.json").read_text())
    meta["sim_version"] = play.SIM_VERSION - 1
    (d / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(play.PlayError, match="sim version"):
        play.cmd_step(d, END)
    assert (d / "actions.jsonl").read_text() == ""


@pytest.mark.parametrize("drop", [("config_hash",), ("config_hash", "sim_version")])
def test_play_refuses_a_season_without_a_config_hash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], drop: tuple[str, ...]
) -> None:
    """A directory from before seasons recorded their config (an older play)
    cannot be checked to replay to the same season, so every command refuses it (it replayed on
    whatever the scenario loads as now)."""
    d = _new(tmp_path, capsys)
    meta = {k: v for k, v in json.loads((d / "meta.json").read_text()).items() if k not in drop}
    (d / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(play.PlayError, match="config") as e:
        play.cmd_step(d, END)
    assert (d / "actions.jsonl").read_text() == ""
    assert "--force" not in str(e.value)  # it would erase the old season's actions
    assert "another directory" in str(e.value)


def test_play_memory_reads_are_logged_and_limited(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Memory reads use the day's read allowance, so they are logged and replayed: a play agent
    gets the runner's 6 reads a day, not unlimited ones."""
    d = _new(tmp_path, capsys)
    for a in ('{"tool": "write_note", "args": {"text": "first"}}', END):
        assert play.cmd_step(d, a) == 0
    capsys.readouterr()
    assert play.cmd_step(d, '{"tool": "read_notes", "args": {}}') == 0
    assert "Day 0: first" in capsys.readouterr().out
    assert play.cmd_step(d, '{"tool": "read_logbook", "args": {"from_day": 0}}') == 0
    assert "Night 0 results" in capsys.readouterr().out
    assert play.cmd_step(d, '{"tool": "read_logbook", "args": {"from_day": 5}}') == 1
    assert "read_logbook takes" in capsys.readouterr().out
    for _ in range(MAX_MEMORY_READS_PER_DAY - 3):
        assert play.cmd_step(d, '{"tool": "read_notes"}') == 0
    capsys.readouterr()
    assert play.cmd_step(d, '{"tool": "read_notes"}') == 1
    assert capsys.readouterr().out == MEMORY_READS_USED + "\n"
    assert len((d / "actions.jsonl").read_text().splitlines()) == 2 + MAX_MEMORY_READS_PER_DAY + 1
    play.cmd_tools(d)
    names = [t["function"]["name"] for t in json.loads(capsys.readouterr().out)]
    assert names[-3:] == ["write_note", "read_notes", "read_logbook"]


def test_new_refuses_an_unknown_scenario(tmp_path: Path) -> None:
    """A wrong name fails at `play new` with the public names, not at the next `play day`."""
    with pytest.raises(play.PlayError, match="public scenarios"):
        play.cmd_new(tmp_path / "x", "city_conference", 0, "test")
    assert not (tmp_path / "x" / "meta.json").exists()


def test_new_keeps_a_played_season_unless_forced(tmp_path: Path, capsys) -> None:
    """`play new` on a directory with actions refuses (it used to erase the season silently);
    --force starts over."""
    d = _new(tmp_path, capsys)
    play.cmd_step(d, json.dumps({"tool": "end_day", "args": {}}))
    before = (d / "actions.jsonl").read_text()
    with pytest.raises(play.PlayError, match="--force"):
        play.cmd_new(d, SCEN, SEED, "test")
    assert (d / "actions.jsonl").read_text() == before
    play.cmd_new(d, SCEN, SEED, "test", force=True)
    assert (d / "actions.jsonl").read_text() == ""


def test_read_notes_without_args_is_accepted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The runner treats a memory read with no arguments as {}; play does the same."""
    d = _new(tmp_path, capsys)
    assert play.cmd_step(d, '{"tool": "read_notes"}') == 0
    assert "Your plan:" in capsys.readouterr().out


def test_new_refuses_a_malformed_generated_name(tmp_path: Path) -> None:
    with pytest.raises(play.PlayError, match="gen:<template>:<seed>"):
        play.cmd_new(tmp_path / "s", "gen:goa_boutique_offseason:x", 0, "x")


def _short_yaml(directory: Path, name: str = "short.yaml") -> Path:
    """The test scenario as a valid 3-day YAML (season trimmed, the late shock dropped)."""
    raw = yaml.safe_load((_scenario_dir() / f"{SCEN}.yaml").read_text())
    raw.update(horizon_days=3, season=[[0, 2, raw["season"][0][2]]], shocks=[])
    path = directory / name
    path.write_text(yaml.safe_dump(raw))
    return path


def test_play_new_stores_an_absolute_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A YAML given by a relative path still loads when a later command runs elsewhere; the meta
    keeps the config's hash."""
    path = _short_yaml(tmp_path)
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "season"
    play.cmd_new(d, "short.yaml", 0, "test")
    meta = json.loads((d / "meta.json").read_text())
    assert meta["scenario"] == str(path.resolve())
    assert meta["config_hash"] == config_hash(load_scenario(str(path)))
    monkeypatch.chdir(tmp_path / "season")
    capsys.readouterr()
    play.cmd_day(d)
    assert "Day 0 (" in capsys.readouterr().out


def test_play_refuses_an_edited_scenario(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Editing the YAML after `play new` would silently rewrite the season's past on replay."""
    path = _short_yaml(tmp_path)
    d = tmp_path / "season"
    play.cmd_new(d, str(path), 0, "test")
    raw = yaml.safe_load(path.read_text())
    raw["fixed_cost_per_day"] += 1
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(play.PlayError, match="config"):
        play.cmd_step(d, END)
    assert (d / "actions.jsonl").read_text() == ""


def test_play_score_records_a_scoring_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scoring failure never loses the episode_end record (as in the runner): its normalised
    fields are null, `score_error` says why, and the diagnostics carry the chat counters."""

    def boom(*args: object, **kwargs: object) -> dict:
        raise RuntimeError("no baselines today")

    monkeypatch.setattr(play.scoring, "score_episode", boom)
    d = tmp_path / "season"
    play.cmd_new(d, str(_short_yaml(tmp_path)), 0, "test")
    play.cmd_step(d, '{"tool": "write_note", "args": {"text": "hold"}}')
    for _ in range(3):
        play.cmd_step(d, END)
    capsys.readouterr()
    assert play.cmd_score(d) == 1
    end = read_trajectory(d / "trajectory.jsonl")[-1]
    assert end["type"] == "episode_end" and end["normalised"] is None
    assert "no baselines today" in end["score_error"]
    assert end["diagnostics"]["notes_written"] == 1
    assert "no baselines today" in json.loads(capsys.readouterr().out)["score_error"]


@pytest.mark.parametrize("number", ["1e999", "NaN", "Infinity"])
def test_play_refuses_a_non_finite_number_and_logs_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], number: str
) -> None:
    """A number strict JSON cannot hold is bad JSON: nothing is logged (an `Infinity` in the
    action log made the season unscorable)."""
    d = _new(tmp_path, capsys, short=True)
    before = (d / "actions.jsonl").read_text()
    raw = '{"tool": "set_marketing_budget", "args": {"daily_amount": ' + number + "}}"
    assert play.cmd_step(d, raw) == 1
    assert "Bad JSON" in capsys.readouterr().out
    assert (d / "actions.jsonl").read_text() == before


def test_play_scores_a_log_with_a_non_finite_number(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A log an older `play` wrote with `Infinity` in it still scores: the call is recorded as
    an invalid one and the trajectory is strict JSON."""
    d = _new(tmp_path, capsys, short=True)
    with (d / "actions.jsonl").open("a") as f:
        f.write('{"tool": "set_marketing_budget", "args": {"daily_amount": Infinity}}\n')
    while not play._replay(*play._load(d)).done:
        play.cmd_step(d, END)
    assert play.cmd_score(d) == 0
    steps = [r for r in read_trajectory(d / "trajectory.jsonl") if r["type"] == "step"]
    assert steps[0]["tool"] == "set_marketing_budget" and steps[0]["invalid"] is True


@pytest.mark.parametrize("broken", ["horizon_days: -3\n", "season: [unclosed\n"])
def test_play_reports_a_scenario_that_does_not_load(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], broken: str
) -> None:
    """A YAML that fails validation, or does not parse, is a clean PlayError for new and for a
    started season (it was a pydantic or yaml traceback)."""
    bad = tmp_path / "bad.yaml"
    bad.write_text(_short_yaml(tmp_path).read_text() + broken)
    with pytest.raises(play.PlayError, match="does not load"):
        play.cmd_new(tmp_path / "s1", str(bad), SEED, "test")
    d = _new(tmp_path, capsys, short=True)
    yml = tmp_path / "short.yaml"
    yml.write_text(yml.read_text() + broken)
    with pytest.raises(play.PlayError, match="does not load"):
        play.cmd_step(d, END)
