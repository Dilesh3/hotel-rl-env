"""The LLM agent runner: drives a ChatBackend through a season of `HotelChatEnv`.

The day rules (a fresh conversation each morning, the memory tools, skipped calls after the day
ended, nudges and the automatic end of a day) are `HotelChatEnv`'s. The runner adds what only a
live model needs: the backend calls with their retries, the trajectory file and progress lines.

- A backend exception is retried twice (backoff 5 s, then 10 s); a third failure ends the day
  (`counters["backend_errors"]`). After `MAX_FAILED_DAYS` consecutive days ended that way the
  backend is treated as dead: the episode stops and `episode_end` is written with
  `"aborted": true`, an `abort_reason` and null score fields (`raw_so_far`/`profit_so_far` are
  kept for diagnosis only), so a dead server never turns into a do-nothing "score".
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace

from hotel_rl_env import scoring
from hotel_rl_env.chat.chat_env import (
    COUNTERS,
    MAX_EMPTY_TURNS,
    MAX_TURNS_PER_DAY,
    ChatStep,
    HotelChatEnv,
)
from hotel_rl_env.chat.memory import MAX_NOTES, Memory
from hotel_rl_env.chat.types import AssistantTurn
from hotel_rl_env.currency import rupees
from hotel_rl_env.env import HotelEnv
from hotel_rl_env.episode import EpisodeResult
from hotel_rl_env.llm.backend import ChatBackend
from hotel_rl_env.trajectory import (
    TrajectoryWriter,
    episode_end_record,
    step_record,
)

BACKEND_RETRIES = 2
MAX_FAILED_DAYS = 2  # consecutive days ended by backend errors before the episode is aborted


class LLMAgent:
    def __init__(
        self,
        backend: ChatBackend,
        max_empty_turns: int = MAX_EMPTY_TURNS,
        max_notes: int = MAX_NOTES,
        max_turns_per_day: int = MAX_TURNS_PER_DAY,
        retry_backoff_s: float = 5.0,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.backend = backend
        self.max_empty_turns = max_empty_turns
        self.max_notes = max_notes
        self.max_turns_per_day = max_turns_per_day
        self.retry_backoff_s = retry_backoff_s
        self.sleep = sleep if sleep is not None else time.sleep
        self.chat: HotelChatEnv | None = None
        self._backend_errors = 0
        self._failed_days = 0  # consecutive days ended by backend errors
        self._last_error = ""

    @property
    def counters(self) -> dict[str, int]:
        """The episode's counters: the chat env's day rules plus the backend errors."""
        c: dict[str, int] = dict.fromkeys(COUNTERS, 0)
        if self.chat is not None:
            c = self.chat.counters
        return {**c, "backend_errors": self._backend_errors}

    @property
    def memory(self) -> Memory:
        assert self.chat is not None, "run an episode first"
        return self.chat.memory

    # ------------------------------------------------------------------ episode

    def run_episode(
        self,
        env: HotelEnv,
        seed: int,
        writer: TrajectoryWriter | None = None,
        progress: Callable[[str], None] | None = None,
        compute_baselines: bool = True,
        scenario_source: str | None = None,
    ) -> EpisodeResult:
        """Run one episode. `compute_baselines` scores it against the baselines of
        `scenario_source` (the name or YAML path the env was built from; default `env.cfg.name`,
        which is only right for an unmodified named scenario). A scoring failure never loses the
        episode_end record: its normalised fields are null and `score_error` says why."""
        self._backend_errors, self._failed_days, self._last_error = 0, 0, ""
        self._writer, self._progress = writer, progress
        chat = HotelChatEnv(
            env,
            max_notes=self.max_notes,
            max_empty_turns=self.max_empty_turns,
            max_turns_per_day=self.max_turns_per_day,
        )
        self.chat = chat
        chat.reset(seed)
        cfg = env.cfg
        source = scenario_source or cfg.name
        self._write(
            chat.meta_record(
                self.backend.model, self.backend.name, scenario_source=source, source="llm"
            )
        )
        abort_reason: str | None = None
        while not chat.done:
            self._run_day(chat)
            if self._failed_days >= MAX_FAILED_DAYS:
                abort_reason = (
                    f"backend errors ended {self._failed_days} consecutive days "
                    f"(last error: {self._last_error})"
                )
                break

        result = EpisodeResult.from_env(env, self.backend.model, cfg.name, seed, **self.counters)
        if abort_reason is not None:
            result = replace(result, diagnostics={**result.diagnostics, "aborted": True})
            self._write(episode_end_record(result, abort_reason=abort_reason))
            return result
        scored, error = None, None
        if compute_baselines:
            try:
                if not scoring.source_matches(source, cfg):
                    raise ValueError(
                        f"the episode's config does not match scenario source {source!r}; "
                        "its baselines would be the wrong reference"
                    )
                scored = scoring.score_episode(
                    result,
                    source,
                    seed,
                    max_tool_calls_per_day=env.max_tool_calls_per_day,
                )
            except Exception as e:  # never lose the episode_end record
                error = f"{type(e).__name__}: {e}"
        self._write(episode_end_record(result, scored, score_error=error))
        return result

    # ------------------------------------------------------------------ one day

    def _run_day(self, chat: HotelChatEnv) -> None:
        """Complete turns until the chat env ends the day (it always does, by its backstop)."""
        while True:
            day = chat.day
            turn, latency, error = self._complete(chat.messages, chat.tools)
            if turn is None:
                self._backend_errors += 1
                self._failed_days += 1
                self._last_error = error
                self._write(
                    step_record(
                        day=day,
                        tool=None,
                        args=None,
                        obs_kind="backend_error",
                        obs_text=f"Backend error: {error}",
                        reward=0.0,
                        invalid=False,
                    )
                )
                self._emit(chat.end_day(counted=False))
                return
            self._failed_days = 0
            step = chat.step(turn, meta={"latency_s": round(latency, 3)})
            self._emit(step)
            if step.day_ended:
                return

    def _complete(
        self, messages: list[dict], tools: list[dict]
    ) -> tuple[AssistantTurn | None, float, str]:
        error = ""
        for attempt in range(BACKEND_RETRIES + 1):
            if attempt:
                self.sleep(self.retry_backoff_s * attempt)
            t0 = time.perf_counter()
            try:
                turn = self.backend.complete(messages, tools)
            except Exception as e:  # any backend failure: retry, then skip the day
                error = f"{type(e).__name__}: {e}"
                continue
            return turn, time.perf_counter() - t0, ""
        return None, 0.0, error

    def _emit(self, step: ChatStep) -> None:
        """Write the step's records; a closed day also prints a progress line."""
        for rec in step.records:
            self._write(rec)
            if rec["type"] == "day_end" and self._progress is not None:
                horizon = self.chat.env.sim.horizon if self.chat is not None else 0
                self._progress(
                    f"day {rec['day'] + 1}/{horizon} profit {rupees(rec['profit'])} "
                    f"rating {rec['rating']:.2f} calls {step.info['calls_today']}"
                )

    def _write(self, record: dict) -> None:
        if self._writer is not None:
            self._writer.write(record)
