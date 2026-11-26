"""Trajectory viewer: replay, verification and the display text of replayed steps."""

from __future__ import annotations

import copy
import importlib.resources
import itertools
import json
import re

import pytest

from hotel_rl_env.chat.prompt import system_prompt
from hotel_rl_env.chat.types import AssistantTurn, ToolCall
from hotel_rl_env.config import TEXT_VERSION, ScenarioConfig, load_scenario
from hotel_rl_env.env import CAP_PREFIX, HotelEnv
from hotel_rl_env.llm.runner import LLMAgent
from hotel_rl_env.llm.scripted import ScriptedBackend
from hotel_rl_env.policies import HeuristicPolicy, run_policy
from hotel_rl_env.trajectory import OBS_TEXT_MAX, TrajectoryWriter, read_trajectory
from hotel_rl_env.viewer import ReplayError, ReplayMismatch, build_bundle, render_html
from hotel_rl_env.viewer.bundle import LOG_ONLY_WARNING, source_kind
from hotel_rl_env.viewer.page import build_page

_ids = itertools.count()
HORIZON = load_scenario("goa_boutique_offseason").horizon_days


def tc(name: str, args: str = "{}") -> ToolCall:
    return ToolCall(id=f"call_{next(_ids)}", name=name, arguments=args)


def turn(*calls: ToolCall, reasoning: str = "", content: str = "") -> AssistantTurn:
    return AssistantTurn(
        content=content,
        reasoning=reasoning,
        tool_calls=list(calls),
        usage={"completion_tokens": 3},
        raw={},
    )


def llm_records(
    turns: list[AssistantTurn], horizon: int = 3, cap: int = 15
) -> tuple[list[dict], ScenarioConfig]:
    cfg = load_scenario("goa_boutique_offseason").model_copy(update={"horizon_days": horizon})
    env = HotelEnv(cfg, max_tool_calls_per_day=cap)
    writer = TrajectoryWriter(None)
    LLMAgent(ScriptedBackend(turns)).run_episode(
        env, seed=0, writer=writer, compute_baselines=False
    )
    return writer.records, cfg


def set_prices(bar: int) -> ToolCall:
    return tc("set_prices", json.dumps({"changes": [{"from_night": 0, "to_night": 2, "bar": bar}]}))


def end_days(n: int) -> list[AssistantTurn]:
    return [turn(tc("end_day")) for _ in range(n)]


def steps_of(records: list[dict]) -> list[dict]:
    return [r for r in records if r["type"] == "step"]


@pytest.fixture(scope="module")
def heuristic_records() -> list[dict]:
    w = TrajectoryWriter(None)
    run_policy(HeuristicPolicy(), "goa_boutique_offseason", 0, writer=w)
    return w.records


def test_heuristic_trajectory_replays_and_verifies(heuristic_records: list[dict]) -> None:
    b = build_bundle(heuristic_records)
    assert b["run"]["mode"] == "replay"
    assert b["run"]["source"] == "baseline"
    assert b["bundle_version"] == 2
    assert len(b["days"]) == HORIZON
    assert all(d["day_end"] is not None for d in b["days"])
    assert sum(len(d["steps"]) for d in b["days"]) == len(steps_of(heuristic_records))


def test_end_day_text_is_a_viewer_summary(heuristic_records: list[dict]) -> None:
    b = build_bundle(heuristic_records)
    first = next(s for s in b["days"][0]["steps"] if s["tool"] == "end_day")
    assert first["text_source"] == "viewer"
    assert first["text"].startswith("Day 0 closed: profit ") and "₹" in first["text"]
    last = b["days"][-1]["steps"][-1]
    assert last["tool"] == "end_day"
    assert last["text"].startswith("Season over")
    assert last["text_source"] == "agent"


def test_memory_reads_are_notes_and_not_replayed() -> None:
    records, cfg = llm_records(
        [
            turn(tc("read_notes"), tc("read_logbook", '{"from_day": 0}'), tc("end_day")),
            turn(tc("end_day")),
            turn(tc("end_day")),
        ]
    )
    b = build_bundle(records, cfg=cfg)
    assert [s["kind"] for s in b["days"][0]["steps"]] == ["note", "note", "control"]


def test_runner_only_steps_are_not_replayed() -> None:
    records, cfg = llm_records(
        [
            turn(tc("write_note", '{"text": "hi"}'), tc("get_operations")),
            turn(),
            turn(tc("end_day"), tc("get_operations")),
            turn(tc("end_day")),
            turn(tc("end_day")),
        ]
    )
    b = build_bundle(records, cfg=cfg)
    assert [s["kind"] for s in b["days"][0]["steps"]] == [
        "note",
        "lookup",
        "runner",
        "control",
        "skipped",
    ]
    assert b["run"]["source"] == "llm"


def test_capped_step_shows_tool_result_and_cap_notice() -> None:
    sets = [set_prices(5000 + 500 * i) for i in range(1, 5)]
    records, cfg = llm_records([turn(*sets), *end_days(3)], cap=3)
    b = build_bundle(records, cfg=cfg)
    steps = b["days"][0]["steps"]
    assert steps[2]["text"].endswith(CAP_PREFIX.strip())
    assert "OK" in steps[2]["text"]
    assert "Day 1" not in steps[2]["text"]
    assert steps[2]["auto_end"] is True
    assert steps[3]["kind"] == "skipped"


def test_unparsable_args_replay_unchanged() -> None:
    records, cfg = llm_records([turn(tc("set_prices", "{not json"), tc("end_day")), *end_days(2)])
    b = build_bundle(records, cfg=cfg)
    step = b["days"][0]["steps"][0]
    assert step["args"] == "{not json"
    assert step["invalid"] is True


def _tamper_setup() -> tuple[list[dict], ScenarioConfig, int, dict]:
    records, cfg = llm_records([turn(tc("get_operations"), tc("end_day")), *end_days(2)])
    target = steps_of(records)[0]
    assert target["tool"] == "get_operations"
    return records, cfg, 0, target


def test_tampered_reward_raises_mismatch() -> None:
    records, cfg, index, target = _tamper_setup()
    bad = copy.deepcopy(records)
    steps_of(bad)[index]["reward"] = 123.0
    with pytest.raises(ReplayMismatch) as ei:
        build_bundle(bad, cfg=cfg)
    assert (ei.value.day, ei.value.index, ei.value.tool) == (target["day"], index, "get_operations")
    assert "123" in str(ei.value)


def test_tampered_obs_text_raises_mismatch() -> None:
    records, cfg, index, target = _tamper_setup()
    bad = copy.deepcopy(records)
    rec = steps_of(bad)[index]
    rec["obs_text"] = rec["obs_text"][:5] + "#" + rec["obs_text"][6:]
    with pytest.raises(ReplayMismatch) as ei:
        build_bundle(bad, cfg=cfg)
    assert (ei.value.day, ei.value.index, ei.value.tool) == (target["day"], index, "get_operations")


def test_older_text_version_checks_behaviour_and_shows_the_recorded_text() -> None:
    """A trajectory recorded under an older TEXT_VERSION (text changed, mechanics did not) still
    replays: rewards, validity and day ends are checked, the text is not, and the page shows the
    text the agent actually saw."""
    records, cfg, index, target = _tamper_setup()
    old = copy.deepcopy(records)
    meta = next(r for r in old if r["type"] == "meta")
    assert meta["text_version"] == TEXT_VERSION
    meta["text_version"] = TEXT_VERSION - 1
    rec = steps_of(old)[index]
    rec["obs_text"] = "recorded under the old text"
    bundle = build_bundle(old, cfg=cfg)
    shown = [s for d in bundle["days"] for s in d["steps"]][index]
    assert shown["text"] == "recorded under the old text"
    bad = copy.deepcopy(old)
    steps_of(bad)[index]["reward"] = 123.0
    with pytest.raises(ReplayMismatch):
        build_bundle(bad, cfg=cfg)


def test_source_kind_inference() -> None:
    assert source_kind({"source": "play", "backend": "x"}) == "play"
    assert source_kind({"backend": "baseline"}) == "baseline"
    assert source_kind({"backend": "play.py"}) == "play"
    assert source_kind({"backend": "claude-code-subagent"}) == "play"
    assert source_kind({"backend": "openai"}) == "llm"


def test_unknown_scenario_raises_replay_error() -> None:
    meta = {
        "type": "meta",
        "scenario": "no_such_scenario",
        "seed": 0,
        "backend": "baseline",
    }
    with pytest.raises(ReplayError):
        build_bundle([meta])


def test_no_meta_raises_replay_error() -> None:
    with pytest.raises(ReplayError):
        build_bundle([])


# --------------------------------------------------------------------------- build_page


def llm_run(
    turns: list[AssistantTurn], horizon: int = 3, cap: int = 15
) -> tuple[list[dict], ScenarioConfig, ScriptedBackend]:
    cfg = load_scenario("goa_boutique_offseason").model_copy(update={"horizon_days": horizon})
    env = HotelEnv(cfg, max_tool_calls_per_day=cap)
    writer = TrajectoryWriter(None)
    be = ScriptedBackend(turns)
    LLMAgent(be).run_episode(env, seed=0, writer=writer, compute_baselines=False)
    return writer.records, cfg, be


def first_call_of_day(be: ScriptedBackend, day: int) -> list[dict]:
    """The messages of the day's first completion (a fresh context has exactly two messages)."""
    return [c for c in be.calls if len(c) == 2][day]


def test_night_matches_day_end_and_lit_rule(heuristic_records: list[dict]) -> None:
    b = build_bundle(heuristic_records)
    assert b["hotel"]["horizon"] == HORIZON
    counts = {t["name"]: t["count"] for t in b["hotel"]["room_types"]}
    type_of = {r["id"]: r["type"] for r in b["hotel"]["rooms"]}
    for d in b["days"]:
        night = d["night"]
        assert night["profit"] == round(d["day_end"]["profit"], 2)
        assert [r["id"] for r in night["rooms"]] == [r["id"] for r in b["hotel"]["rooms"]]
        for name, count in counts.items():
            rooms = [r for r in night["rooms"] if type_of[r["id"]] == name]
            lit = [r for r in rooms if r["lit"]]
            assert len(lit) == night["occupied"][name] <= count
            if any(r["status"] == "out_of_order" for r in lit):
                assert all(r["lit"] for r in rooms if r["status"] == "in_service")
    assert b["days"][0]["weekday"] == "Monday"


def test_context_matches_play_and_runner_reconstruction() -> None:
    records, cfg, be = llm_run(
        [turn(tc("write_note", '{"text": "  raise prices  "}'), tc("end_day")), *end_days(2)]
    )
    b = build_bundle(records, cfg=cfg)
    d0, d1 = b["days"][0]["context"], b["days"][1]["context"]
    assert d0["label"] == "Morning message sent to the model"
    assert d0["system"].startswith(system_prompt())
    assert "Your notes: (none yet)" in d0["user"]
    assert "- Day 0: raise prices" in d1["user"]
    assert "Night 0 (Mon): occupancy" in d1["user"]
    for day in range(3):
        ctx = b["days"][day]["context"]
        msgs = first_call_of_day(be, day)
        assert (ctx["system"], ctx["user"]) == (msgs[0]["content"], msgs[1]["content"])


def test_capped_day_context_matches_runner() -> None:
    sets = [set_prices(5000 + 500 * i) for i in range(1, 5)]
    records, cfg, be = llm_run([turn(*sets), *end_days(3)], cap=3)
    b = build_bundle(records, cfg=cfg)
    ctx = b["days"][1]["context"]
    msgs = first_call_of_day(be, 1)
    assert (ctx["system"], ctx["user"]) == (msgs[0]["content"], msgs[1]["content"])


def test_night_has_operations_panels(heuristic_records: list[dict]) -> None:
    """Occupancy by type, ADR, RevPAR, comp rate, walks, staffing by department,
    out-of-order and PM-overdue counts, the survey average and the ledger lines."""
    b = build_bundle(heuristic_records)
    cfg = load_scenario("goa_boutique_offseason")
    for d in b["days"]:
        n = d["night"]
        assert set(n["occupied"]) == {"standard", "premium"}
        assert n["comp_rate"] > 0
        assert n["revpar"] == round(n["room_revenue"] / cfg.total_rooms, 2)
        assert set(n["staffing"]) == {"housekeeping", "front_desk", "maintenance"}
        for row in n["staffing"].values():
            assert set(row) == {"work", "capacity", "premium_hours", "approved", "filled"}
        assert 0 <= n["out_of_order"] <= cfg.total_rooms  # at the night's seating
        assert n["pm_overdue"] >= 0
        assert n["survey"] is None or set(n["survey"]) == {
            "n",
            "clean",
            "condition",
            "service",
            "value",
        }
    assert any(d["night"]["survey"] for d in b["days"])


def test_page_has_operations_panels(heuristic_bundle: dict) -> None:
    js = (_ASSETS / "viewer.js").read_text()
    for label in ("Staffing", "Comp rate", "PM overdue", "RevPAR", "Survey"):
        assert label in js, label
    assert "sub_ratings" not in js and "on_duty" not in js


def test_baseline_context_is_the_briefing(heuristic_records: list[dict]) -> None:
    b = build_bundle(heuristic_records)
    ctx = b["days"][1]["context"]
    assert ctx["system"] is None
    assert ctx["label"].startswith("Morning briefing")
    assert ctx["user"]


def test_log_only_bundle() -> None:
    records, _, _ = llm_run([turn(tc("get_operations"), tc("end_day")), *end_days(2)])
    bad = copy.deepcopy(records)
    steps_of(bad)[0]["reward"] = 123.0
    b = build_bundle(bad, log_only=True)
    assert b["run"]["mode"] == "log_only"
    assert b["hotel"] is None
    assert all(d["night"] is None for d in b["days"])
    assert b["run"]["warning"]
    assert b["days"][0]["context"]["label"].startswith("Not recorded")
    assert b["days"][0]["context"]["user"] == ""
    end0 = next(r for r in steps_of(bad) if r["day"] == 0 and r["tool"] == "end_day")
    assert b["days"][1]["context"]["user"] == end0["obs_text"]
    assert b["days"][1]["context"]["system"] is None
    assert b["days"][0]["steps"][0]["truncated"] is False


def test_aborted_and_torn_trajectories_build(heuristic_records: list[dict]) -> None:
    class Dead:
        name = "x"
        model = "x"

        def complete(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
            raise RuntimeError("down")

    cfg = load_scenario("goa_boutique_offseason").model_copy(update={"horizon_days": 5})
    w = TrajectoryWriter(None)
    agent = LLMAgent(Dead(), retry_backoff_s=0, sleep=lambda s: None)
    agent.run_episode(HotelEnv(cfg), seed=0, writer=w, compute_baselines=False)
    b = build_bundle(w.records, cfg=cfg)
    assert b["score"] is None
    assert b["run"]["aborted"] is True
    assert b["run"]["abort_reason"]

    torn = build_bundle(heuristic_records[:-40])
    assert torn["run"]["complete"] is False
    assert torn["score"] is None


def test_meta_only_trajectory_builds_with_no_days() -> None:
    meta = {
        "type": "meta",
        "scenario": "goa_boutique_offseason",
        "seed": 0,
        "difficulty": "easy",
        "backend": "baseline",
    }
    assert build_bundle([meta])["days"] == []
    assert build_bundle([meta], log_only=True)["days"] == []


def test_score_uses_baselines_argument_when_record_has_none(
    heuristic_records: list[dict],
) -> None:
    given = {
        "raw": 1.0,
        "normalised": 0.5,
        "normalised_clipped": 0.5,
        "baselines": {"do_nothing": 0.0, "heuristic": 1.0, "oracle": 2.0},
    }
    b = build_bundle(heuristic_records, baselines=given)
    assert b["score"]["baselines"]["oracle"] == 2.0
    assert b["notes_final"] is None


def test_skipped_write_note_is_not_a_saved_note() -> None:
    records, cfg, be = llm_run(
        [turn(tc("end_day"), tc("write_note", '{"text": "ghost"}')), *end_days(2)]
    )
    b = build_bundle(records, cfg=cfg)
    assert [s["kind"] for s in b["days"][0]["steps"]] == ["control", "skipped"]
    ctx = b["days"][1]["context"]
    assert "ghost" not in ctx["user"]
    msgs = first_call_of_day(be, 1)
    assert (ctx["system"], ctx["user"]) == (msgs[0]["content"], msgs[1]["content"])
    assert b["notes_final"] == []


def test_notes_final_for_llm_runs() -> None:
    records, cfg, _ = llm_run(
        [turn(tc("write_note", '{"text": "a"}'), tc("end_day")), *end_days(2)]
    )
    assert build_bundle(records, cfg=cfg)["notes_final"] == ["Day 0: a"]


# --------------------------------------------------------------------------- the page

_ASSETS = importlib.resources.files("hotel_rl_env.viewer") / "assets"
_SVG_NS = "http://www.w3.org/2000/svg"


def embedded_bundle(page: str) -> dict:
    m = re.search(r'<script type="application/json" id="bundle">(.*?)</script>', page, re.S)
    assert m is not None
    return json.loads(m.group(1))


@pytest.fixture(scope="module")
def heuristic_bundle(heuristic_records: list[dict]) -> dict:
    return build_bundle(heuristic_records)


def test_render_embeds_bundle_and_is_deterministic(heuristic_bundle: dict) -> None:
    page = render_html(heuristic_bundle)
    assert page == render_html(copy.deepcopy(heuristic_bundle))
    assert embedded_bundle(page) == heuristic_bundle
    assert "<title>goa_boutique_offseason s0 · heuristic</title>" in page
    for placeholder in ("/*__CSS__*/", "/*__JS__*/", "__BUNDLE__", "__TITLE__"):
        assert placeholder not in page


def test_render_escapes_hostile_text(heuristic_bundle: dict) -> None:
    b = copy.deepcopy(heuristic_bundle)
    hostile = "</script><img src=x onerror=alert(1)> ✓ café"
    b["days"][0]["steps"][0]["reasoning"] = hostile
    b["run"]["model"] = "<b>&model</b>"
    page = render_html(b)
    assert "</script><img" not in page
    assert "<b>&model" not in page
    assert "<title>goa_boutique_offseason s0 · &lt;b&gt;&amp;model&lt;/b&gt;</title>" in page
    got = embedded_bundle(page)
    assert got["days"][0]["steps"][0]["reasoning"] == hostile
    assert got == b


def test_title_without_a_model_uses_the_source(heuristic_bundle: dict) -> None:
    b = copy.deepcopy(heuristic_bundle)
    b["run"]["model"] = None
    assert "<title>goa_boutique_offseason s0 · baseline</title>" in render_html(b)
    b["run"]["source"] = None
    assert "<title>goa_boutique_offseason s0</title>" in render_html(b)


def test_assets_are_offline_and_never_use_innerhtml() -> None:
    for name in ("viewer.html", "viewer.css", "viewer.js"):
        text = (_ASSETS / name).read_text(encoding="utf-8").replace(_SVG_NS, "")
        assert "http://" not in text and "https://" not in text, name
    js = (_ASSETS / "viewer.js").read_text(encoding="utf-8")
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert banned not in js, banned


def test_assets_ship_in_the_wheel() -> None:
    assert (_ASSETS / "viewer.js").is_file()


# --------------------------------------------------------------------------- malformed files


def test_tampered_day_end_profit_raises_mismatch() -> None:
    records, cfg, _, _ = _tamper_setup()
    bad = copy.deepcopy(records)
    next(r for r in bad if r["type"] == "day_end")["profit"] += 1.0
    with pytest.raises(ReplayMismatch, match="day_end profit"):
        build_bundle(bad, cfg=cfg)


def test_episode_end_before_the_replay_finishes_raises_mismatch() -> None:
    records, cfg, _, _ = _tamper_setup()
    last_day = max(r["day"] for r in steps_of(records))
    cut = [r for r in records if r.get("day") != last_day or r["type"] == "episode_end"]
    assert cut[-1]["type"] == "episode_end" and not cut[-1].get("aborted")
    with pytest.raises(ReplayMismatch, match="replay not finished"):
        build_bundle(cut, cfg=cfg)


def test_step_after_the_season_is_over_raises_mismatch() -> None:
    records, cfg, _, _ = _tamper_setup()
    extra = copy.deepcopy(steps_of(records)[0])
    bad = [*records[:-1], extra, records[-1]]
    with pytest.raises(ReplayMismatch, match="season is over"):
        build_bundle(bad, cfg=cfg)


def test_step_without_obs_text_raises_replay_error() -> None:
    records, cfg, _, _ = _tamper_setup()
    bad = copy.deepcopy(records)
    del steps_of(bad)[0]["obs_text"]
    with pytest.raises(ReplayError, match="obs_text"):
        build_bundle(bad, cfg=cfg)


# --------------------------------------------------------------------------- log-only honesty


def test_log_only_context_is_flagged_as_partial_and_cut() -> None:
    records, cfg, _ = llm_run([turn(tc("get_operations"), tc("end_day")), *end_days(2)])
    assert build_bundle(records, cfg=cfg)["days"][1]["context"]["truncated"] is False
    bad = copy.deepcopy(records)
    end0 = next(r for r in steps_of(bad) if r["day"] == 0 and r["tool"] == "end_day")
    end0["obs_text"] = "x" * OBS_TEXT_MAX
    b = build_bundle(bad, log_only=True)
    assert b["days"][0]["context"]["truncated"] is False
    assert b["days"][1]["context"]["truncated"] is True
    assert b["days"][2]["context"]["truncated"] is False
    # an llm run's model also got notes, KPI lines and a system message; the log has none
    assert "not in the log" in b["days"][1]["context"]["label"]


def test_log_only_capped_steps_are_detected() -> None:
    sets = [set_prices(5000 + 500 * i) for i in range(1, 5)]
    records, _ = llm_records([turn(*sets), *end_days(3)], cap=3)
    b = build_bundle(records, log_only=True)
    capped = b["days"][0]["steps"][2]
    assert capped["auto_end"] is True
    assert capped["text"].startswith(CAP_PREFIX)
    assert capped["text_source"] == "viewer"
    assert "the log does not hold" in capped["text_label"]
    assert b["days"][0]["steps"][0]["auto_end"] is False


def test_view_builds_log_only_page_for_an_older_sim_version() -> None:
    path = "tests/fixtures/old-sim-version.jsonl"
    page = build_page(read_trajectory(path))
    assert "log-only" in page
    assert LOG_ONLY_WARNING[:30] in page


# --------------------------------------------------------------------------- recorded limits


def _limited_run() -> tuple[list[dict], ScenarioConfig]:
    """A run under non-default day rules: 2 notes shown each morning, 3 lookups a day."""
    cfg = load_scenario("goa_boutique_offseason").model_copy(update={"horizon_days": 3})
    env = HotelEnv(cfg, max_tool_calls_per_day=15, max_lookups_per_day=3)
    notes = [tc("write_note", json.dumps({"text": f"note {i}"})) for i in range(3)]
    looks = [tc("get_operations") for _ in range(4)]  # the 4th counts as a decision call
    turns = [turn(*notes, tc("read_notes"), *looks, tc("end_day")), *end_days(2)]
    w = TrajectoryWriter(None)
    LLMAgent(ScriptedBackend(turns), max_notes=2).run_episode(
        env, seed=0, writer=w, compute_baselines=False
    )
    return w.records, cfg


def test_viewer_replays_numpy_arguments() -> None:
    """A run whose tool calls carried numpy numbers replays and verifies (it raised a mismatch:
    the record held the arguments' repr, which replays as a rejected call)."""
    import numpy as np

    cfg = load_scenario("goa_boutique_offseason").model_copy(update={"horizon_days": 2})
    call = ToolCall("np0", "set_marketing_budget", {"daily_amount": np.int64(1500)})  # type: ignore[arg-type]
    w = TrajectoryWriter(None)
    LLMAgent(ScriptedBackend([turn(call, tc("end_day")), *end_days(1)])).run_episode(
        HotelEnv(cfg), seed=0, writer=w, compute_baselines=False
    )
    assert steps_of(w.records)[0]["args"] == {"daily_amount": 1500}
    build_bundle(w.records, cfg=cfg)


def test_a_baseline_trajectory_is_refused_on_another_config() -> None:
    """A baseline's meta records the config it ran on, so replaying it on an edited scenario is
    refused as such (it was a reward mismatch, found days into the replay)."""
    from hotel_rl_env.config import config_hash

    w = TrajectoryWriter(None)
    run_policy(HeuristicPolicy(), "goa_boutique_offseason", 0, writer=w)
    cfg = load_scenario("goa_boutique_offseason")
    assert w.records[0]["config_hash"] == config_hash(cfg)
    with pytest.raises(ReplayError, match="ran on config"):
        build_bundle(w.records, cfg=cfg.model_copy(update={"comp_base": 9999.0}))


@pytest.mark.parametrize("value", [float("nan"), 10**5000, {1, 2}], ids=["nan", "too-long", "set"])
def test_viewer_replays_a_direct_call_with_arguments_json_cannot_hold(value: object) -> None:
    """`chat.call` with Python arguments strict JSON cannot hold runs the call it records (their
    text, which is invalid), so the replay matches; it ran the object and recorded the text."""
    from hotel_rl_env.chat.chat_env import HotelChatEnv

    cfg = load_scenario("goa_boutique_offseason").model_copy(update={"horizon_days": 2})
    chat = HotelChatEnv(cfg)
    chat.reset(0)
    w = TrajectoryWriter(None)
    w.write(chat.meta_record("direct", "test"))
    res = chat.call("set_marketing_budget", {"daily_amount": value})
    assert res.invalid
    records = list(res.records)
    while not chat.done:
        records += chat.call("end_day").records
    for r in records:
        w.write(r)
    build_bundle(w.records, cfg=cfg)


def test_viewer_replays_with_the_recorded_limits() -> None:
    """The replay runs under the limits the meta records: the lookup allowance (every result's
    calls-left line), the notes shown each morning, and the system prompt that states them."""
    records, cfg = _limited_run()
    assert (records[0]["max_lookups_per_day"], records[0]["max_notes"]) == (3, 2)
    b = build_bundle(records, cfg=cfg)
    assert b["notes_final"] == ["Day 0: note 1", "Day 0: note 2"]
    assert b["days"][1]["context"]["system"].startswith(system_prompt(2))


def test_viewer_checks_memory_steps_and_the_recorded_notes() -> None:
    """Memory tools replay like env calls (a forged read is caught), and the notes and plan a
    day_end record holds must be what the replay holds."""
    records, cfg = _limited_run()
    forged = copy.deepcopy(records)
    read = next(r for r in steps_of(forged) if r["tool"] == "read_notes")
    read["obs_text"] = "forged"
    with pytest.raises(ReplayMismatch, match="first difference"):
        build_bundle(forged, cfg=cfg)
    forged = copy.deepcopy(records)
    next(r for r in forged if r["type"] == "day_end")["notes"] = ["Day 0: forged"]
    with pytest.raises(ReplayMismatch, match="notes"):
        build_bundle(forged, cfg=cfg)


def test_viewer_refuses_a_trajectory_of_another_config() -> None:
    records, cfg = _limited_run()
    other = cfg.model_copy(update={"fixed_cost_per_day": cfg.fixed_cost_per_day + 1})
    with pytest.raises(ReplayError, match="config"):
        build_bundle(records, cfg=other)


def test_play_cap_day_is_shown_like_llm() -> None:
    """play goes through the same chat env: a capped call printed the call's own result and the
    cap notice, exactly what the runner sends a model, not the record's next-morning text."""
    sets = [set_prices(5000 + 500 * i) for i in range(1, 5)]
    records, cfg = llm_records([turn(*sets), *end_days(3)], cap=3)
    llm = build_bundle(records, cfg=cfg)["days"][0]["steps"][2]
    played = copy.deepcopy(records)
    played[0]["source"] = "play"
    shown = build_bundle(played, cfg=cfg)["days"][0]["steps"][2]
    assert shown["auto_end"] is True
    assert (shown["text"], shown["text_source"]) == (llm["text"], "agent")
    assert shown["text"].endswith(CAP_PREFIX.strip())
    logged = build_bundle(played, log_only=True)["days"][0]["steps"][2]
    assert logged["text_source"] == "viewer" and "the log does not hold" in logged["text_label"]


def test_older_text_version_labels_the_rebuilt_context() -> None:
    records, cfg, _, _ = _tamper_setup()
    old = copy.deepcopy(records)
    next(r for r in old if r["type"] == "meta")["text_version"] = TEXT_VERSION - 1
    label = build_bundle(old, cfg=cfg)["days"][0]["context"]["label"]
    assert "rebuilt" in label and f"text version {TEXT_VERSION - 1}" in label
