"""A backend that replays canned assistant turns (tests and demos)."""

from __future__ import annotations

import copy

from hotel_rl_env.chat.types import AssistantTurn


class ScriptedBackend:
    name = "scripted"
    model = "scripted"

    def __init__(self, turns: list[AssistantTurn]) -> None:
        self.turns = list(turns)
        self.calls: list[list[dict]] = []  # a snapshot of the messages of every call
        self.tools: list[list[dict]] = []  # the tools offered on every call

    def complete(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        self.calls.append(copy.deepcopy(messages))
        self.tools.append(copy.deepcopy(tools))
        if not self.turns:
            raise IndexError("ScriptedBackend has no turns left")
        return self.turns.pop(0)
