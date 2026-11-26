"""scripts/benchmark_report.py: which seasons enter the benchmark table."""

from __future__ import annotations

import json
from pathlib import Path

import benchmark_report

from hotel_rl_env.config import SIM_VERSION, TEXT_VERSION

BASE = {"do_nothing": 100.0, "heuristic": 150.0, "oracle": 200.0}


def _season(
    root: Path,
    name: str,
    *,
    text_version: int | None,
    finished: bool = True,
    sim_version: int = SIM_VERSION,
    score_error: str | None = None,
) -> None:
    d = root / name
    d.mkdir(parents=True)
    meta: dict = {"type": "meta", "scenario": "delhi_city_conference", "seed": int(name[-4:])}
    meta["sim_version"] = sim_version
    if text_version is not None:
        meta["text_version"] = text_version
    recs = [meta]
    if finished:
        end = {"type": "episode_end", "raw": 160.0, "normalised": 0.6, "baselines": BASE}
        if score_error is not None:
            end |= {"normalised": None, "baselines": None, "score_error": score_error}
        recs.append(end | {"diagnostics": {"walked": 0}})
    (d / "trajectory.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")


def test_collect_sorts_seasons_into_scored_unfinished_and_stale(tmp_path: Path) -> None:
    _season(tmp_path, "sonnet-delhi_city_conference-s1000", text_version=TEXT_VERSION)
    _season(
        tmp_path, "sonnet-delhi_city_conference-s1001", text_version=TEXT_VERSION, finished=False
    )
    _season(tmp_path, "sonnet-delhi_city_conference-s1002", text_version=TEXT_VERSION - 1)
    _season(tmp_path, "sonnet-delhi_city_conference-s1003", text_version=None)  # predates the key
    _season(tmp_path, "other-delhi_city_conference-s1004", text_version=TEXT_VERSION)
    rows, unfinished, stale, unscored = benchmark_report.collect(tmp_path, "sonnet")
    assert [r["seed"] for r in rows["delhi_city_conference"]] == [1000]
    assert rows["delhi_city_conference"][0]["none"] == 100.0
    assert unfinished == ["sonnet-delhi_city_conference-s1001"]
    assert stale == ["sonnet-delhi_city_conference-s1002", "sonnet-delhi_city_conference-s1003"]

    assert unscored == []


def test_collect_skips_other_sim_versions_and_names_unscored_seasons(tmp_path: Path) -> None:
    """A season from other mechanics is stale even with the current text; a finished season whose
    scoring failed is reported as not scored, not as unfinished."""
    _season(tmp_path, "sonnet-delhi_city_conference-s1000", text_version=TEXT_VERSION)
    _season(
        tmp_path,
        "sonnet-delhi_city_conference-s1001",
        text_version=TEXT_VERSION,
        sim_version=SIM_VERSION - 1,
    )
    _season(
        tmp_path,
        "sonnet-delhi_city_conference-s1002",
        text_version=TEXT_VERSION,
        score_error="ValueError: no baselines",
    )
    rows, unfinished, stale, unscored = benchmark_report.collect(tmp_path, "sonnet")
    assert [r["seed"] for r in rows["delhi_city_conference"]] == [1000]
    assert unfinished == []
    assert stale == ["sonnet-delhi_city_conference-s1001"]
    assert unscored == ["sonnet-delhi_city_conference-s1002"]
