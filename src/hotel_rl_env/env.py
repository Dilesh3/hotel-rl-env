"""HotelEnv: the gym-style episode protocol on top of the Simulation.

It adds the daily call limits (decision calls; lookups have their own allowance, since reading
reports costs a manager only time), observations (text for LLMs, data for programs), rewards (daily
profit, plus the terminal value on the last day), the decision log (the system of record behind the
daily change log) and diagnostics. Invariant: the sum of rewards over an episode equals the
raw score.
"""

from __future__ import annotations

import copy
from typing import Literal, SupportsIndex

from pydantic import BaseModel

from hotel_rl_env.config import ScenarioConfig, load_scenario
from hotel_rl_env.currency import rupees
from hotel_rl_env.sim.engine import Simulation
from hotel_rl_env.tools import (
    REJECTED,
    TOOLS,
    ToolError,
    dispatch,
    openai_tool_schemas,
    render_briefing,
    render_hotel_facts,
)
from hotel_rl_env.tools.json_args import as_called, record_args

CAP_PREFIX = "Tool-call limit reached; day ended automatically.\n"
NO_TOOL = (
    f'{REJECTED}. An action must name a tool: {{"tool": <name>, "args": {{...}}}}. '
    'Example: {"tool": "read_inbox", "args": {}}'
)
DEFAULT_TOOL_CAP = 15  # decision calls per day


class Observation(BaseModel):
    kind: Literal["briefing", "tool_result", "error"]
    day: int
    text: str
    data: dict


class HotelEnv:
    def __init__(
        self,
        scenario: str | ScenarioConfig,
        max_tool_calls_per_day: int = DEFAULT_TOOL_CAP,
        max_lookups_per_day: int | None = None,
    ) -> None:
        """`max_tool_calls_per_day` caps decision calls (every call except lookups and end_day,
        invalid calls included); reaching it ends the day. Lookups (get_*, read_inbox) have their
        own allowance (default: the same number); beyond it they count as decision calls, so a
        day always ends. A `ScenarioConfig` is copied, so the caller's object is never shared."""
        if max_tool_calls_per_day < 1:
            raise ValueError("max_tool_calls_per_day must be >= 1")
        if max_lookups_per_day is not None and max_lookups_per_day < 0:
            raise ValueError("max_lookups_per_day must be >= 0")
        if isinstance(scenario, str):
            self.cfg = load_scenario(scenario)
        else:
            self.cfg = scenario.model_copy(deep=True)
        self.max_tool_calls_per_day = max_tool_calls_per_day
        self.max_lookups_per_day = (
            max_tool_calls_per_day if max_lookups_per_day is None else max_lookups_per_day
        )
        self._sim: Simulation | None = None
        self._reset_counters()

    def _reset_counters(self) -> None:
        self.episode_rewards: list[float] = []
        self.invalid_actions = 0
        self.auto_end_days = 0
        self.tool_calls_total = 0
        self.tool_calls_today = 0
        self.lookups_today = 0
        self._terminal_value = 0.0
        # Every non-lookup call except end_day: {day, tool, args, ok, message}.
        self.decision_log: list[dict] = []

    # ------------------------------------------------------------------ protocol

    @property
    def sim(self) -> Simulation:
        if self._sim is None:
            raise RuntimeError("call reset() first")
        return self._sim

    def reset(self, seed: SupportsIndex) -> tuple[Observation, dict]:
        """Start a season; `seed` is an int or any integer type (numpy's), normalised to int."""
        self._sim = Simulation(self.cfg, seed)
        self._reset_counters()
        return self.briefing(), self._info(invalid=False, auto=False)

    def step(self, action: object) -> tuple[Observation, float, bool, bool, dict]:
        """Run one action: {"tool": name, "args": {...}} (or {"name", "arguments"}). Anything else
        is accepted and counted as an invalid call, since agents send arbitrary JSON. `end_day`
        ignores its arguments: the control call always ends the day."""
        sim = self.sim
        if sim.done:
            raise RuntimeError("episode is over; call reset()")
        self.tool_calls_total += 1
        name, args = unpack_action(action)
        args = as_called(args)  # a value JSON cannot hold runs as the text it records
        if name == "end_day":
            obs, reward = self._end_day()
            return obs, reward, sim.done, False, self._info(invalid=False, auto=False)

        spec = TOOLS.get(name) if name is not None else None
        if (
            spec is not None
            and spec.kind == "lookup"
            and self.lookups_today < self.max_lookups_per_day
        ):
            self.lookups_today += 1
        else:
            self.tool_calls_today += 1
        invalid = False
        day = sim.state.day
        try:
            if name is None:
                raise ToolError(NO_TOOL)
            res = dispatch(sim, name, args)
            obs = Observation(kind="tool_result", day=day, text=res.text, data=res.data)
        except ToolError as e:
            invalid = True
            self.invalid_actions += 1
            obs = Observation(kind="error", day=day, text=str(e), data={"error": str(e)})
        if spec is None or spec.kind != "lookup":
            self.decision_log.append(
                {
                    "day": day,
                    "tool": name,
                    "args": record_args(args),
                    "ok": not invalid,
                    "message": obs.text,
                }
            )

        if self.tool_calls_today >= self.max_tool_calls_per_day:
            self.auto_end_days += 1
            last = obs
            obs, reward = self._end_day()
            obs = obs.model_copy(update={"text": CAP_PREFIX + obs.text})
            info = self._info(invalid=invalid, auto=True)
            info["tool_result"] = last.model_dump()
            return obs, reward, sim.done, False, info

        self.episode_rewards.append(0.0)
        obs = obs.model_copy(update={"text": f"{obs.text}\n{self.calls_left_text()}"})
        return obs, 0.0, False, False, self._info(invalid=invalid, auto=False)

    def calls_left_text(self) -> str:
        dec = self.max_tool_calls_per_day - self.tool_calls_today
        look = self.max_lookups_per_day - self.lookups_today
        return f"[Left today: {dec} decision calls, {look} lookups]"

    def tool_schemas(self) -> list[dict]:
        return openai_tool_schemas()

    def oracle_view(self) -> dict:
        return self.sim.oracle_view()

    def clone(self) -> HotelEnv:
        """An independent copy of the episode so far: the same actions continue both identically
        (every random draw is keyed by seed and purpose, so no generator state is shared)."""
        return copy.deepcopy(self)

    # ------------------------------------------------------------------ internals

    def _end_day(self) -> tuple[Observation, float]:
        sim = self.sim
        r = sim.end_day()
        self.tool_calls_today = 0
        self.lookups_today = 0
        self._terminal_value = r.terminal_value
        reward = r.profit + r.terminal_value
        self.episode_rewards.append(reward)
        if r.done:
            return self._summary(), reward
        return self.briefing(), reward

    def briefing(self) -> Observation:
        """This morning's briefing (day 0's carries the hotel facts), as `reset` and a closing
        `end_day` return it."""
        d = self.sim.view_briefing()
        text = render_briefing(d)
        if d["day"] == 0:  # the manager learns the hotel's standing facts on day 0
            facts = self.sim.view_hotel_facts()
            footer = text.rindex("\n") + 1
            text = text[:footer] + self.hotel_facts_text() + "\n" + text[footer:]
            d = {**d, "hotel_facts": facts}
        return Observation(kind="briefing", day=d["day"], text=text, data=d)

    def hotel_facts_text(self) -> str:
        """The hotel's standing facts and the daily call limits as text (for an LLM runner's
        system prompt; also in the day-0 briefing)."""
        limits = (
            f"Daily limits: {self.max_tool_calls_per_day} decision calls (every tool except "
            f"lookups and end_day; invalid calls count) and {self.max_lookups_per_day} lookups "
            "(get_* and read_inbox; further lookups count as decision calls). Using the last "
            "decision call ends the day."
        )
        return render_hotel_facts(self.sim.view_hotel_facts()) + "\n" + limits

    def score(self) -> dict:
        profit = self.sim.total_profit
        return {
            "raw": profit + self._terminal_value,
            "profit": profit,
            "terminal_value": self._terminal_value,
            "diagnostics": self.diagnostics(),
        }

    def _summary(self) -> Observation:
        sim = self.sim
        score = self.score()
        d = score["diagnostics"]
        text = "\n".join(
            [
                f"Season over after {sim.horizon} days.",
                f"Total profit {rupees(score['profit'])}; terminal value (guest satisfaction and "
                f"rooms) {rupees(score['terminal_value'])}; raw score {rupees(score['raw'])}.",
                f"Occupancy {100 * d['occupancy_avg']:.1f}%, ADR {rupees(d['adr'], paise=True)}, "
                f"RevPAR {rupees(d['revpar'], paise=True)}; walked {d['walked']}; "
                f"inbox items answered {d['events_answered']}, expired {d['events_expired']}.",
            ]
        )
        data = {"day": sim.state.day, "season_over": True, "score": score}
        return Observation(kind="briefing", day=sim.state.day, text=text, data=data)

    def _info(self, *, invalid: bool, auto: bool) -> dict:
        sim = self.sim
        info: dict = {
            "day": sim.state.day,
            "tool_calls_today": self.tool_calls_today,
            "lookups_today": self.lookups_today,
            "invalid_action": invalid,
            "auto_end_day": auto,
        }
        if sim.done:
            info["score"] = self.score()
        return info

    def diagnostics(self) -> dict:
        """Reported, never rewarded."""
        sim = self.sim
        st, cfg = sim.state, sim.cfg
        stats = st.night_stats
        occupied = sum(sum(ns.occupied.values()) for ns in stats)
        room_rev = sum(ns.room_revenue for ns in stats)
        capacity = cfg.total_rooms * len(stats)
        answerable = [ev for ev in st.events if ev.options]
        return {
            "occupancy_avg": occupied / capacity if capacity else 0.0,
            "adr": room_rev / occupied if occupied else 0.0,
            "revpar": room_rev / capacity if capacity else 0.0,
            "walked": sum(ns.walked for ns in stats),
            "upgraded": sum(ns.upgraded for ns in stats),
            "no_shows": sum(ns.no_shows for ns in stats),
            "cancellations": sum(ns.cancellations for ns in stats),
            "out_of_order_room_nights": sum(ns.out_of_order for ns in stats),
            "premium_hours": sum(sum(ns.premium_hours.values()) for ns in stats),
            "survey_responses": len(st.survey),
            "invalid_actions": self.invalid_actions,
            "auto_end_days": self.auto_end_days,
            "events_answered": sum(ev.status not in ("open", "expired") for ev in answerable),
            "events_expired": sum(ev.status == "expired" for ev in answerable),
            "total_profit": sim.total_profit,
            "terminal_value": self._terminal_value,
        }


def unpack_action(action: object) -> tuple[str | None, object]:
    """(tool, args) as `step` reads them: {'tool', 'args'} or {'name', 'arguments'}; anything
    else names no tool. Writers use it to record what the env actually ran."""
    if not isinstance(action, dict):
        return None, None
    name = action.get("tool", action.get("name"))
    args = action.get("args", action.get("arguments"))
    return (name if isinstance(name, str) else None), args
