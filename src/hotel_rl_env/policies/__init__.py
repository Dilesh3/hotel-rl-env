"""Every non-LLM policy: do-nothing, the heuristic, the oracle, and the anti-goal variants."""

from hotel_rl_env.policies.base import DoNothingPolicy, Policy, action
from hotel_rl_env.policies.degenerate import (
    AcceptAllGroups,
    AlwaysMaxPrice,
    AlwaysMinPrice,
    EndNeglectStaff,
    EndPumpMinPrice,
    MaxMarketing,
    MaxOverbook,
    RunDown,
    SlashHeadcountDay0,
)
from hotel_rl_env.policies.heuristic import DayContext, HeuristicPolicy
from hotel_rl_env.policies.oracle import OracleDayContext, OraclePolicy
from hotel_rl_env.policies.runner import run_policy

__all__ = [
    "AcceptAllGroups",
    "AlwaysMaxPrice",
    "AlwaysMinPrice",
    "DayContext",
    "DoNothingPolicy",
    "EndNeglectStaff",
    "EndPumpMinPrice",
    "HeuristicPolicy",
    "MaxMarketing",
    "MaxOverbook",
    "OracleDayContext",
    "OraclePolicy",
    "Policy",
    "RunDown",
    "SlashHeadcountDay0",
    "action",
    "run_policy",
]
