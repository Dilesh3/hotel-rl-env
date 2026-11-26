"""JSONL trajectory writer and reader.

One JSON object per line, keys sorted, so identical episodes give byte-identical files.
"""

from __future__ import annotations

import copy
import json
from importlib.metadata import version
from pathlib import Path
from types import TracebackType
from typing import IO, TYPE_CHECKING, Self

from hotel_rl_env.config import SIM_VERSION, TEXT_VERSION
from hotel_rl_env.sim.guests import public_rating

if TYPE_CHECKING:
    from hotel_rl_env.env import HotelEnv
    from hotel_rl_env.episode import EpisodeResult

OBS_TEXT_MAX = 2000


class TrajectoryWriter:
    """Write records to `path` as JSONL; with `path=None` keep them in `.records` instead."""

    def __init__(self, path: Path | str | None) -> None:
        self.path = None if path is None else Path(path)
        self.records: list[dict] = []
        self._fh: IO[str] | None = None

    def __enter__(self) -> Self:
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("w", encoding="utf-8")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def write(self, record: dict) -> None:
        if self.path is None:
            self.records.append(copy.deepcopy(record))
            return
        if self._fh is None:
            raise RuntimeError("TrajectoryWriter is not open; use it as a context manager")
        # strict JSON (no NaN or Infinity): the viewer and other readers parse it as such
        self._fh.write(json.dumps(record, sort_keys=True, default=float, allow_nan=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def read_trajectory(path: Path | str) -> list[dict]:
    """Parse a JSONL trajectory. An unparseable *final* line (a write cut short by Ctrl-C or a
    crash) is skipped; a broken line anywhere else raises `json.JSONDecodeError`."""
    with Path(path).open(encoding="utf-8") as fh:
        lines = [line for line in fh if line.strip()]
    records = []
    for i, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break
            raise
    return records


def text_version(meta: dict) -> int:
    """The trajectory's text version (`config.TEXT_VERSION`); 1 before it was recorded."""
    return int(meta.get("text_version", 1))


def sim_version(meta: dict) -> int:
    """The simulation version a trajectory was recorded with (1 for files that predate the key)."""
    return int(meta.get("sim_version", 1))


# --------------------------------------------------------------------------- record builders
# Shared by run_policy and the LLM runner so the record formats cannot drift.


def meta_record(scenario: str, seed: int, model: str, backend: str, **extra: object) -> dict:
    return {
        "type": "meta",
        "scenario": scenario,
        "seed": seed,
        "model": model,
        "backend": backend,
        "version": version("hotel-rl-env"),
        "sim_version": SIM_VERSION,
        "text_version": TEXT_VERSION,
        **extra,
    }


def step_record(
    *,
    day: int,
    tool: str | None,
    args: object,
    obs_kind: str,
    obs_text: str,
    reward: float,
    invalid: bool,
    reasoning: str = "",
    content: str = "",
    latency_s: float = 0.0,
    usage: dict | None = None,
    text_parsed: bool = False,
    **extra: object,
) -> dict:
    """One tool call (or a turn with none) as the trajectory records it. `extra` adds fields
    (e.g. a trainer's own per-turn data); it may not replace the record's own."""
    rec = {
        "type": "step",
        "day": day,
        "tool": tool,
        "args": args,
        "obs_kind": obs_kind,
        "obs_text": obs_text[:OBS_TEXT_MAX],
        "reward": reward,
        "invalid": invalid,
        "reasoning": reasoning,
        "content": content,
        "latency_s": latency_s,
        "usage": {} if usage is None else usage,
    }
    if text_parsed:
        rec["text_parsed"] = True
    clash = sorted(set(extra) & (set(rec) | {"text_parsed"}))
    if clash:
        raise ValueError(f"extra fields may not replace the step record's own: {clash}")
    rec.update(extra)
    return rec


def day_end_record(
    env: HotelEnv, day: int, notes: list[str] | None = None, plan: str | None = None
) -> dict:
    """The closed day's profit (from the ledger) and the public rating after it (display only).
    An LLM or play run also records the agent's memory at the end of the day: its dated notes and
    its plan slot, so a replay can check the next morning's context."""
    led = next(x for x in env.sim.state.ledger if x.day == day)
    rec: dict = {
        "type": "day_end",
        "day": day,
        "profit": led.profit,
        "rating": public_rating(env.sim.cfg, env.sim.state.stays),
    }
    if notes is not None:
        rec["notes"] = list(notes)
    if plan is not None:
        rec["plan"] = plan
    return rec


def episode_end_record(
    result: EpisodeResult,
    scored: dict | None = None,
    score_error: str | None = None,
    abort_reason: str | None = None,
) -> dict:
    """`scored` is `score_episode(...)` output; without it the normalised fields are null.
    `score_error` (only present when set) says why scoring failed.

    With `abort_reason` the episode stopped early (e.g. a dead backend): `aborted` is true and
    every score field is null; the partial raw and profit go to `raw_so_far`/`profit_so_far`,
    which are diagnostics, not a score."""
    if abort_reason is not None:
        return {
            "type": "episode_end",
            "aborted": True,
            "abort_reason": abort_reason,
            "raw": None,
            "profit": None,
            "terminal_value": None,
            "normalised": None,
            "normalised_clipped": None,
            "diagnostics": result.diagnostics,
            "baselines": None,
            "raw_so_far": result.raw,
            "profit_so_far": result.profit,
        }
    extra = {} if score_error is None else {"score_error": score_error}
    return {
        "type": "episode_end",
        "raw": result.raw,
        "profit": result.profit,
        "terminal_value": result.terminal_value,
        "normalised": None if scored is None else scored["normalised"],
        "normalised_clipped": None if scored is None else scored["normalised_clipped"],
        "diagnostics": result.diagnostics,
        "baselines": None if scored is None else scored["baselines"],
        **extra,
    }
