"""HotelChatEnv: the day protocol for chat models, one assistant turn at a time.

This is the environment an RL trainer drives, and the one `LLMAgent` and `play` run on, so the
three share one implementation of the rules:

- Every day starts a fresh conversation (`context.build_day_messages`: system prompt with the
  hotel facts, then the agent's memory, settings, change log, KPI history and flash report).
- `step(turn)` executes the turn's tool calls in order and appends the assistant message and one
  tool message per call to `messages`. The memory tools (`write_note`, `read_notes`,
  `read_logbook`) run here and never count against the env's daily limits; every other call goes
  to `HotelEnv.step`.
- Calls after the day ended in the same turn (an `end_day`, or the env's call cap) are not run;
  each gets `SKIPPED`.
- An empty turn (no tool calls) gets `NUDGE`; after `max_empty_turns` consecutive nudges, or
  `max_turns_per_day` turns, the env ends the day itself (`counters["llm_auto_end_day"]`).
- When the day ends, `messages` becomes the next morning's conversation (empty once the season is
  over) and `ChatStep.ended_messages` holds the finished day's.

A turn is an `AssistantTurn` (taken as its backend parsed it), an OpenAI-shaped assistant message,
or plain text. A message or text with no structured tool calls gets the same text fallback the
OpenAI-compatible backend applies (`text_calls.parse_text_tool_calls`).

Rewards (`reward=`): "raw" is the env's, each day's profit when it closes plus the terminal value on
the last day, so a season's rewards sum to its raw score. "normalised" subtracts do-nothing's
reward on the same day and seed and divides by the season's oracle - do-nothing gap
(`scoring.reward_reference`), so a season's rewards sum to its unclipped normalised score: the
metric the benchmark reports, on one scale across scenarios, with the day-to-day market swings
that do-nothing also sees taken out. Each step also returns its trajectory records (step and
day_end, as `trajectory` defines them, always with raw rewards) for a writer to keep.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any, Literal, SupportsIndex

from hotel_rl_env import scoring
from hotel_rl_env.chat.context import build_day_messages, read_logbook
from hotel_rl_env.chat.memory import (
    MAX_MEMORY_READS_PER_DAY,
    MAX_NOTES,
    MEMORY_READS_USED,
    Memory,
    memory_args,
    memory_tool_schemas,
)
from hotel_rl_env.chat.text_calls import parse_text_tool_calls, split_think
from hotel_rl_env.chat.types import AssistantTurn, ToolCall
from hotel_rl_env.config import ScenarioConfig, config_hash, portable_source
from hotel_rl_env.env import CAP_PREFIX, DEFAULT_TOOL_CAP, HotelEnv, Observation
from hotel_rl_env.sim.checks import shown
from hotel_rl_env.tools import json_args
from hotel_rl_env.trajectory import day_end_record, meta_record, step_record

NUDGE = "Call a tool, or call end_day to finish the day."
SKIPPED = "Skipped: the day already ended."
END_DAY = "end_day"
AUTO_END_CONTENT = "(auto end_day by the runner)"
MAX_EMPTY_TURNS = 1  # nudges in a row before the env ends the day
MAX_TURNS_PER_DAY = 20  # assistant turns a day before the env ends it (a backstop)
# The day rules' counters (`counters`), each 0 at reset.
COUNTERS = ("llm_auto_end_day", "skipped_calls", "notes_written", "completions", "text_tool_calls")
_DERIVED = object()  # `record_args` not given: derive it from the call's arguments
# Fields of a step record the env owns: a turn's `meta` may add fields but not set these.
_OWN_FIELDS = frozenset(
    {"type", "day", "tool", "args", "obs_kind", "obs_text", "reward", "invalid", "reasoning"}
    | {"content", "usage", "text_parsed"}
)


@dataclass
class CallResult:
    """One executed tool call. `text` is the tool message the model sees; `records` are the
    trajectory records (the step, then the day_end record if the call closed the day). An env
    call also keeps the env's full observation (`obs`; the record holds its first 2000
    characters) and its step `info`; a memory tool has neither."""

    text: str
    kind: str
    invalid: bool
    reward: float
    day_ended: bool
    records: list[dict]
    obs: Observation | None = None
    info: dict = field(default_factory=dict)


@dataclass
class ChatStep:
    """The outcome of one assistant turn (or of the env ending the day itself).

    `messages` is the conversation to continue: the next morning's when `day_ended` (empty once
    the season is over). `ended_messages` is the finished day's whole conversation, normalised:
    each assistant message as the env read it (OpenAI shape, arguments as JSON strings, the turn's
    raw payload under the private key `_raw`), not the object the caller passed. `reward` is in
    the env's reward mode; `info` holds the day (`day`), the raw reward (`raw_reward`) and, when
    the day ended, `calls_today` (the calls it ran)."""

    tool_messages: list[dict]
    reward: float
    day_ended: bool
    done: bool
    messages: list[dict]
    ended_messages: list[dict] | None
    records: list[dict]
    info: dict = field(default_factory=dict)


class HotelChatEnv:
    def __init__(
        self,
        scenario: str | ScenarioConfig | HotelEnv,
        *,
        max_tool_calls_per_day: int = DEFAULT_TOOL_CAP,
        max_lookups_per_day: int | None = None,
        max_notes: int = MAX_NOTES,
        max_empty_turns: int = MAX_EMPTY_TURNS,
        max_turns_per_day: int = MAX_TURNS_PER_DAY,
        reward: Literal["raw", "normalised"] = "raw",
        scenario_source: str | None = None,
    ) -> None:
        """`scenario` is a scenario name or YAML path, a config, or an existing `HotelEnv` (used
        as is; the call limits are then its own). The normalised reward needs the name or path
        the config came from (`scenario_source`; default the name given, else the config's name),
        since its baselines are run from it."""
        if reward not in ("raw", "normalised"):
            raise ValueError(f"reward must be 'raw' or 'normalised', got {reward!r}")
        if max_notes < 1:
            raise ValueError(f"max_notes must be >= 1, got {max_notes}")
        self.reward_mode = reward
        source = scenario if isinstance(scenario, str) else scenario_source
        self.scenario_source = None if source is None else portable_source(source)
        self._ref: scoring.RewardReference | None = None
        if isinstance(scenario, HotelEnv):
            self.env = scenario
        else:
            self.env = HotelEnv(
                scenario,
                max_tool_calls_per_day=max_tool_calls_per_day,
                max_lookups_per_day=max_lookups_per_day,
            )
        self.max_notes = max_notes
        self.max_empty_turns = max_empty_turns
        self.max_turns_per_day = max_turns_per_day
        self.tools: list[dict] = [*self.env.tool_schemas(), *memory_tool_schemas(max_notes)]
        self._known = {t["function"]["name"] for t in self.tools}
        self.memory = Memory(max_notes=max_notes)
        self.messages: list[dict] = []
        self.counters: dict[str, int] = {}
        self._reset_day()

    # ------------------------------------------------------------------ protocol

    def reset(self, seed: SupportsIndex) -> list[dict]:
        """Start a season; returns day 0's messages (also `self.messages`)."""
        self.env.reset(seed)
        self.seed = self.env.sim.seed  # normalised to int (the meta record is JSON)
        self._ref = self._reference(self.seed) if self.reward_mode == "normalised" else None
        self.memory = Memory(max_notes=self.max_notes)
        self.counters = dict.fromkeys(COUNTERS, 0)
        self._text_ids = 0  # ids of calls parsed from text stay unique across turns
        self._start_day()
        return self.messages

    @property
    def done(self) -> bool:
        return self.env.sim.done

    @property
    def day(self) -> int:
        return self.env.sim.state.day

    def step(self, turn: AssistantTurn | dict | str, *, meta: dict | None = None) -> ChatStep:
        """Run one assistant turn. `meta` adds fields to the turn's first trajectory record
        (e.g. the runner's `latency_s`)."""
        self._check_open()
        _check_meta(meta)
        turn = self._as_turn(turn)
        day = self.day
        self.counters["completions"] += 1
        self._turns += 1
        self.messages.append(_assistant_message(turn))
        turn_meta: dict = {
            "reasoning": turn.reasoning,
            "content": turn.content,
            **(meta or {}),
            "usage": turn.usage,
        }
        if turn.raw.get("text_tool_calls"):
            self.counters["text_tool_calls"] += 1
            turn_meta["text_parsed"] = True
        records: list[dict] = []
        tool_messages: list[dict] = []
        reward, ended = 0.0, False
        if not turn.tool_calls:
            self._empty += 1
            records.append(_meta_record(day, "no_tool_call", NUDGE, turn_meta))
            if self._empty > self.max_empty_turns:
                return self._auto_end(day, records, tool_messages, reward)
            self.messages.append({"role": "user", "content": NUDGE})
        else:
            self._empty = 0
            for tc in turn.tool_calls:
                if ended:
                    self.counters["skipped_calls"] += 1
                    tool_messages.append(_tool_message(tc, SKIPPED))
                    records.append(
                        _record(
                            day,
                            tc.name,
                            json_args.record_args(tc.arguments),
                            "skipped",
                            SKIPPED,
                            0.0,
                            False,
                            turn_meta,
                        )
                    )
                    turn_meta = {}
                    continue
                res = self._call(day, tc.name, tc.arguments, _DERIVED, turn_meta)
                turn_meta = {}  # per-turn fields go on the turn's first record only
                tool_messages.append(_tool_message(tc, res.text))
                records += res.records
                reward += res.reward
                ended = res.day_ended
            self.messages += tool_messages
        if ended:
            return self._close(day, records, tool_messages, reward)
        if self._turns >= self.max_turns_per_day:  # the per-day backstop
            return self._auto_end(day, records, tool_messages, reward)
        info = {"day": day, "raw_reward": _raw(records), "invalid_calls": _invalid(records)}
        return ChatStep(
            tool_messages, reward, False, False, list(self.messages), None, records, info
        )

    def end_day(self, *, counted: bool = True) -> ChatStep:
        """End the day on the agent's behalf (counted in `llm_auto_end_day` unless the caller's
        own failure, e.g. a dead backend, caused it)."""
        self._check_open()
        return self._auto_end(self.day, [], [], 0.0, counted=counted)

    def call(
        self, name: str | None, args: object = None, *, record_args: object = _DERIVED
    ) -> CallResult:
        """Run one tool call outside a turn (no assistant message is kept), as `play` does.
        `args` may be a dict, a JSON string or None. `record_args` is what the trajectory records
        (default: `args`, parsed when it is a JSON string). A call that ends the day moves
        `messages` to the next morning."""
        self._check_open()
        res = self._call(self.day, name, args, record_args, {})
        if res.day_ended:
            self._start_day()
        return res

    def score(self) -> dict:
        return self.env.score()

    def meta_record(
        self, model: str, backend: str, *, scenario_source: str | None = None, **extra: object
    ) -> dict:
        """The trajectory's meta record for this season (after `reset`): scenario, seed, model and
        backend, the scenario source and its config hash, and every limit the day rules run
        under, so a scorer or viewer can rebuild exactly this env. `extra` adds fields."""
        env = self.env
        return meta_record(
            env.cfg.name,
            self.seed,
            model,
            backend,
            scenario_source=portable_source(
                scenario_source or self.scenario_source or env.cfg.name
            ),
            config_hash=config_hash(env.cfg),
            max_tool_calls_per_day=env.max_tool_calls_per_day,
            max_lookups_per_day=env.max_lookups_per_day,
            max_notes=self.max_notes,
            max_empty_turns=self.max_empty_turns,
            max_turns_per_day=self.max_turns_per_day,
            **extra,
        )

    def clone(self) -> HotelChatEnv:
        """An independent copy: the same state, memory and conversation; stepping one never
        changes the other, and the same turns continue both identically."""
        return copy.deepcopy(self)

    # ------------------------------------------------------------------ internals

    def _reference(self, seed: int) -> scoring.RewardReference:
        """The normalised reward's reference, after checking the source is this config."""
        source = self.scenario_source or self.env.cfg.name
        if not scoring.source_matches(source, self.env.cfg):
            raise ValueError(
                f"the normalised reward needs the scenario name or YAML path this config came "
                f"from (scenario_source); {source!r} gives another config"
            )
        return scoring.reward_reference(source, seed, self.env.max_tool_calls_per_day)

    def _day_reward(self, day: int, raw: float) -> float:
        """A closed day's reward in the env's mode."""
        return raw if self._ref is None else self._ref.normalise_day(day, raw)

    def _check_open(self) -> None:
        if self.done:
            raise RuntimeError("the season is over; call reset()")

    def _reset_day(self) -> None:
        self._turns = 0
        self._empty = 0
        self._memory_reads = 0
        self.calls_today = 0

    def _start_day(self) -> None:
        self._reset_day()
        if self.done:
            self.messages = []
        else:
            self.messages = build_day_messages(
                self.env, self.memory.notes, self.memory.plan, self.max_notes
            )

    def _as_turn(self, turn: AssistantTurn | dict | str) -> AssistantTurn:
        """An `AssistantTurn` as parsed (its call arguments as JSON strings); a message or text
        with the text-call fallback. A message's content may be a string or a list of parts."""
        if isinstance(turn, AssistantTurn):
            if all(isinstance(tc.arguments, str) for tc in turn.tool_calls):
                return turn
            calls = [
                dataclasses.replace(tc, arguments=_json_args(tc.arguments))
                for tc in turn.tool_calls
            ]
            return dataclasses.replace(turn, tool_calls=calls)
        msg: dict[str, Any] = (
            {"role": "assistant", "content": turn} if isinstance(turn, str) else dict(turn)
        )
        content, think = split_think(_text_of(msg.get("content")))
        reasoning = str(msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
        reasoning = "\n".join(p for p in (reasoning, think) if p)
        calls = [_tool_call(i, tc) for i, tc in enumerate(_listed(msg.get("tool_calls")))]
        raw = {k: v for k, v in msg.items() if not k.startswith("_")}
        if not calls and content:
            calls = parse_text_tool_calls(content, self._known, self._text_ids)
            if calls:
                self._text_ids += len(calls)
                raw["text_tool_calls"] = True
        usage = msg.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        return AssistantTurn(content, reasoning, calls, usage, raw)

    def _call(
        self, day: int, name: str | None, args: object, record_args: object, turn_meta: dict
    ) -> CallResult:
        """Run one call: a memory tool here, anything else through the env."""
        self.calls_today += 1
        args = json_args.as_called(args)  # the call runs as its record replays
        if record_args is _DERIVED:
            record_args = json_args.record_args(args)
        if name == "write_note":
            parsed = Memory.parse(memory_args(args))
            text, invalid = self.memory.write(day, memory_args(args))
            if parsed is not None:
                record_args = {"text": parsed[0], "slot": parsed[1]}  # as stored: a replay matches
            if not invalid:
                self.counters["notes_written"] += 1
            kind = "error" if invalid else "tool_result"
            rec = _record(day, name, record_args, kind, text, 0.0, invalid, turn_meta)
            return CallResult(text, kind, invalid, 0.0, False, [rec])
        if name in ("read_notes", "read_logbook"):
            margs = memory_args(args)
            self._memory_reads += 1
            if self._memory_reads > MAX_MEMORY_READS_PER_DAY:
                text, invalid = MEMORY_READS_USED, True
            elif name == "read_notes":
                text, invalid = self.memory.read(margs)
            else:
                text, invalid = read_logbook(self.env, margs)
            kind = "error" if invalid else "tool_result"
            rec = _record(day, name, record_args, kind, text, 0.0, invalid, turn_meta)
            return CallResult(text, kind, invalid, 0.0, False, [rec])

        env = self.env
        obs, reward, done, _, info = env.step({"tool": name, "args": args})
        ended = done or self.day != day
        text = obs.text
        if info.get("auto_end_day"):  # the model sees its call's result and the cap note
            tool_result = info.get("tool_result") or {}
            text = "\n\n".join(p for p in (tool_result.get("text", ""), CAP_PREFIX.strip()) if p)
        invalid = bool(info["invalid_action"])
        records = [_record(day, name, record_args, obs.kind, obs.text, reward, invalid, turn_meta)]
        if ended:
            records.append(self._day_end(day))
        if ended:  # the day's reward arrives on the step that closed it
            reward = self._day_reward(day, reward)
        return CallResult(text, obs.kind, invalid, reward, ended, records, obs, info)

    def _day_end(self, day: int) -> dict:
        return day_end_record(self.env, day, notes=self.memory.notes, plan=self.memory.plan)

    def _auto_end(
        self,
        day: int,
        records: list[dict],
        tool_messages: list[dict],
        reward: float,
        counted: bool = True,
    ) -> ChatStep:
        if counted:
            self.counters["llm_auto_end_day"] += 1
        obs, r, _, _, info = self.env.step({"tool": END_DAY, "args": {}})
        meta = {"content": AUTO_END_CONTENT}
        records.append(
            _record(day, END_DAY, {}, obs.kind, obs.text, r, info["invalid_action"], meta)
        )
        records.append(self._day_end(day))
        return self._close(day, records, tool_messages, reward + self._day_reward(day, r))

    def _close(
        self, day: int, records: list[dict], tool_messages: list[dict], reward: float
    ) -> ChatStep:
        ended, calls = self.messages, self.calls_today
        self._start_day()
        info = {
            "day": day,
            "raw_reward": _raw(records),
            "invalid_calls": _invalid(records),
            "calls_today": calls,
        }
        return ChatStep(
            tool_messages, reward, True, self.done, list(self.messages), ended, records, info
        )


def _check_meta(meta: dict | None) -> None:
    """A turn's `meta` adds JSON fields to its first record; refused (ValueError) before anything
    runs if it would set a field the env owns or could not be written."""
    if not meta:
        return
    clash = sorted(set(meta) & _OWN_FIELDS)
    if clash:
        raise ValueError(f"meta may not set the step record's own fields: {clash}")
    try:
        json.dumps(meta, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise ValueError(f"meta must be strict JSON: {e}") from None


def _raw(records: list[dict]) -> float:
    """The raw reward of a step's records."""
    return sum(r["reward"] for r in records if r["type"] == "step")


def _invalid(records: list[dict]) -> int:
    """How many of a step's calls were invalid (env and memory tools alike)."""
    return sum(1 for r in records if r["type"] == "step" and r["invalid"])


def _record(
    day: int,
    tool: str | None,
    args: object,
    kind: str,
    text: str,
    reward: float,
    invalid: bool,
    turn_meta: dict,
) -> dict:
    return step_record(
        day=day,
        tool=tool,
        args=args,
        obs_kind=kind,
        obs_text=text,
        reward=reward,
        invalid=invalid,
        **turn_meta,
    )


def _meta_record(day: int, kind: str, text: str, turn_meta: dict) -> dict:
    """A step record for a turn that made no tool call."""
    return _record(day, None, None, kind, text, 0.0, False, turn_meta)


def _json_args(arguments: object) -> str:
    """A call's arguments as a JSON string (None is ""; numpy numbers as plain numbers); a value
    strict JSON cannot hold becomes its repr, which the env then rejects as unparsable."""
    if arguments is None:
        return ""
    if isinstance(arguments, str):
        return arguments
    try:
        return json_args.to_json(arguments)
    except TypeError, ValueError:
        return shown(arguments)


def _listed(tool_calls: object) -> list:
    """A message's tool calls as a list: one call object alone is one call; anything else that is
    not a list is none."""
    if isinstance(tool_calls, dict):
        return [tool_calls]
    return tool_calls if isinstance(tool_calls, list) else []


def _tool_call(i: int, tc: object) -> ToolCall:
    """One OpenAI-shaped tool call (`{"id", "function": {"name", "arguments"}}`, or the function's
    fields at the top level). A malformed one becomes a call the env rejects, never a crash."""
    tc = tc if isinstance(tc, dict) else {}
    fn = tc.get("function", tc)
    fn = fn if isinstance(fn, dict) else {}
    name = fn.get("name")
    call_id = tc.get("id")
    return ToolCall(
        _as_text(call_id) if call_id not in (None, "") else f"call_{i}",
        "" if name is None else _as_text(name),
        _json_args(fn.get("arguments")),
    )


def _as_text(value: object) -> str:
    """A call's id or name as text: a string as it is, anything else by `checks.shown`."""
    return value if isinstance(value, str) else shown(value)


def _text_of(content: object) -> str:
    """A message's text: a string, or the text parts of a list of content parts."""
    if isinstance(content, list):
        texts = (p.get("text") if isinstance(p, dict) else p for p in content)
        return "\n".join(x for x in texts if isinstance(x, str))
    return content if isinstance(content, str) else ""


def _assistant_message(turn: AssistantTurn) -> dict:
    msg: dict = {"role": "assistant", "content": turn.content}
    if turn.tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments},
            }
            for tc in turn.tool_calls
        ]
    msg["_raw"] = turn.raw
    return msg


def _tool_message(tc: ToolCall, content: str) -> dict:
    return {"role": "tool", "tool_call_id": tc.id, "content": content}
