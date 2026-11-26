"""The system prompt: the rules of the day, before the hotel facts. It states the memory
limits and the change log's span from the constants that enforce them."""

from __future__ import annotations

from hotel_rl_env.chat.memory import MAX_MEMORY_READS_PER_DAY, MAX_NOTES, MAX_NOTES_PER_DAY

CHANGE_LOG_DAYS = 10  # days of decisions in the morning's change log


def system_prompt(max_notes: int = MAX_NOTES) -> str:
    """The system prompt for an env that shows `max_notes` dated notes each morning."""
    return f"""\
You are the general manager of one hotel for a whole season.

Goal: maximise the season's score: total profit plus the terminal value at season end (guest \
satisfaction and the rooms' preventive-maintenance state). The hotel facts below state every \
rule and number the score uses.

How each day works:
- Each morning you get a fresh context: this prompt with the hotel facts, your plan and notes, \
the current settings, the change log of your decisions over the last {CHANGE_LOG_DAYS} days (OK \
or REJECTED, with the conversion on the nights each price change touched), the KPI history and \
the morning flash report. Nothing else carries over from earlier days.
- Look things up, make decisions, then call end_day. Each end_day closes the night and moves \
the season forward one day; day and night numbers are 0-based.
- Decision calls and lookups have daily limits (in the hotel facts). Using the last decision \
call ends the day automatically.
- Inbox items have answer-by days; an item you don't answer takes its stated default.
- write_note saves memory and costs no call. A note (slot "note") is stamped with the day; \
the most recent {max_notes} are shown. The plan (slot "plan") is one standing text that stays \
until you write a new plan. read_notes returns the notes you wrote; read_logbook returns the \
system of record (your decisions and each night's results) for a range of days. Neither costs a \
call; you can write up to {MAX_NOTES_PER_DAY} notes and make up to {MAX_MEMORY_READS_PER_DAY} \
memory reads (read_notes, read_logbook) a day.

Nobody will tell you how guests respond to your prices or marketing: learn it from your \
results.

Respond only with tool calls."""
