"""Build the standalone page from trajectory records, filling in missing baseline scores."""

from __future__ import annotations

import sys

from hotel_rl_env.config import SIM_VERSION
from hotel_rl_env.scoring import score_record
from hotel_rl_env.trajectory import sim_version
from hotel_rl_env.viewer.bundle import build_bundle, score_section
from hotel_rl_env.viewer.render import render_html


def fill_baselines(records: list[dict]) -> dict | None:
    """Score a finished, unscored episode against the baselines (what `score` does).

    Returns None unless there is a non-aborted `episode_end` without baselines and without a
    `score_error` (a runner that refused its baselines must not be silently overridden).
    """
    meta = next((r for r in records if r.get("type") == "meta"), None)
    end = next((r for r in reversed(records) if r.get("type") == "episode_end"), None)
    if meta is None or end is None:
        return None
    if end.get("aborted") or end.get("score_error") or end.get("baselines") is not None:
        return None
    return score_record(meta, end)


def build_page(
    records: list[dict], *, log_only: bool = False, compute_baselines: bool = True
) -> str:
    """The HTML page for a trajectory. Log-only runs never get baselines (another sim version).

    The bundle is built (replayed and verified) first, so a mismatching file fails before the
    seconds of baseline runs."""
    meta = next((r for r in records if r.get("type") == "meta"), {})
    if sim_version(meta) != SIM_VERSION:
        log_only = True
    bundle = build_bundle(records, log_only=log_only)
    if compute_baselines and not log_only:
        try:
            baselines = fill_baselines(records)
        except Exception as e:  # the page is still useful without baselines
            print(f"note: baselines not computed ({e})", file=sys.stderr)
        else:
            bundle["score"] = score_section(records, baselines)
    return render_html(bundle)
