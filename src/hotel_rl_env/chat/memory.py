"""The agent's memory: the write_note, read_notes and read_logbook tools, their schemas
and daily limits, and the notes and plan they store. None of them counts against the env's daily
limits. `read_logbook` itself renders the system of record, so it lives in `context`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from hotel_rl_env.tools.json_args import parse_json_args

NOTE_MAX_CHARS = 500
PLAN_MAX_CHARS = 1000
MAX_NOTES = 5  # dated notes shown each morning (the most recent)
LOGBOOK_MAX_DAYS = 14  # days per read_logbook call
LOGBOOK_MAX_CHARS = 24_000  # one read_logbook reply
NOTES_REPLY_MAX_CHARS = 24_000  # one read_notes reply
MAX_NOTES_PER_DAY = 10  # dated notes a day (so one day's notes always fit one read_notes reply)
MAX_MEMORY_READS_PER_DAY = 6  # read_notes and read_logbook calls a day (a whole season's logbook)
SLOTS = ("note", "plan")

_DAY = {"type": "integer", "minimum": 0}


def memory_tool_schemas(max_notes: int = MAX_NOTES) -> list[dict]:
    """The write_note, read_notes and read_logbook schemas, stating the limits (`max_notes` dated
    notes shown each morning)."""
    write_note = {
        "type": "function",
        "function": {
            "name": "write_note",
            "description": (
                "Save memory for later mornings; does not count toward the daily limits. "
                f'slot "note" (default): a dated note, max {NOTE_MAX_CHARS} characters and '
                f"{MAX_NOTES_PER_DAY} a day; the {max_notes} most recent are shown each morning. "
                f'slot "plan": replaces your standing plan, max {PLAN_MAX_CHARS} characters; it '
                "stays until you write a new plan."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The note or plan."},
                    "slot": {
                        "type": "string",
                        "enum": list(SLOTS),
                        "default": "note",
                        "description": f'"note" (dated, the {max_notes} most recent kept) or '
                        '"plan".',
                    },
                },
                "required": ["text"],
            },
        },
    }
    read_notes = {
        "type": "function",
        "function": {
            "name": "read_notes",
            "description": (
                "Read back your dated notes, oldest first (the morning shows only the "
                f"{max_notes} most recent), and your plan; optionally only notes from from_day "
                f"to to_day. A reply holds at most {NOTES_REPLY_MAX_CHARS:,} characters and says "
                f"where to continue. Costs no call; at most {MAX_MEMORY_READS_PER_DAY} memory "
                "reads (read_notes, read_logbook) a day."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "from_day": {**_DAY, "description": "First day (default: the first)."},
                    "to_day": {**_DAY, "description": "Last day (default: today)."},
                },
            },
        },
    }
    read_logbook = {
        "type": "function",
        "function": {
            "name": "read_logbook",
            "description": (
                "Read the system of record for days from_day to to_day (at most "
                f"{LOGBOOK_MAX_DAYS} days and {LOGBOOK_MAX_CHARS:,} characters a reply): every "
                "decision call with OK or REJECTED and its result, and each closed night's "
                f"results. Costs no call; at most {MAX_MEMORY_READS_PER_DAY} memory reads "
                "(read_notes, read_logbook) a day."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "from_day": {**_DAY, "description": "First day."},
                    "to_day": {**_DAY, "description": "Last day (default: today)."},
                },
                "required": ["from_day"],
            },
        },
    }
    return [write_note, read_notes, read_logbook]


MEMORY_TOOLS: tuple[str, ...] = tuple(s["function"]["name"] for s in memory_tool_schemas())

NOTE_USAGE = (
    'write_note needs {"text": "<your note>"}, optionally with "slot": "note" or "plan"; '
    "nothing was saved."
)
READ_NOTES_USAGE = (
    'read_notes takes {} or {"from_day": d1, "to_day": d2} with whole days 0 <= d1 <= d2.'
)
NOTES_PER_DAY_USED = (
    f'Not saved: at most {MAX_NOTES_PER_DAY} notes a day. Fold it into your plan (slot "plan") '
    "or write it tomorrow."
)
MEMORY_READS_USED = (
    f"Not read: at most {MAX_MEMORY_READS_PER_DAY} memory reads a day (read_notes and "
    "read_logbook together), and today's are used. Ask again tomorrow."
)
READ_LOGBOOK_USAGE = (
    'read_logbook takes {"from_day": d1} or {"from_day": d1, "to_day": d2} with whole days '
    "0 <= d1 <= d2 and d1 no later than today"
)


def day_range(args: object, default_from: int | None, today: int) -> tuple[int, int] | None:
    """(from_day, to_day) from a reader's arguments, or None when they are unusable. `to_day`
    defaults to today and is clipped to it; a missing `from_day` takes `default_from` (None:
    required)."""
    if not isinstance(args, dict) or set(args) - {"from_day", "to_day"}:
        return None
    a, b = args.get("from_day", default_from), args.get("to_day", today)
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in (a, b)):
        return None
    assert isinstance(a, int) and isinstance(b, int)
    if a < 0 or b < a or a > today:
        return None
    return a, min(b, today)


# --------------------------------------------------------------------------- memory


def memory_args(args: object) -> object:
    """A memory tool's arguments, parsed as the env parses a tool's (`parse_json_args`), with
    unparsable JSON as None (the tool then answers with its usage). The chat env and `play` read
    them alike."""
    try:
        return parse_json_args(args)
    except ValueError:
        return None


@dataclass
class Memory:
    """The agent's notes (dated, the most recent `max_notes`) and its plan slot. One class for the
    runner and `play`, so both store memory identically."""

    notes: list[str] = field(default_factory=list)
    plan: str = ""
    max_notes: int = MAX_NOTES
    all_notes: list[str] = field(default_factory=list)  # every note, for read_notes

    @staticmethod
    def parse(args: object) -> tuple[str, str] | None:
        """(text, slot) from write_note arguments, or None when they are unusable (an unknown
        key included, as every tool but end_day refuses one; end_day always ends the day)."""
        if not isinstance(args, dict) or set(args) - {"text", "slot"}:
            return None
        text, slot = args.get("text"), args.get("slot", "note")
        if not isinstance(text, str) or not text.strip() or slot not in SLOTS:
            return None
        limit = PLAN_MAX_CHARS if slot == "plan" else NOTE_MAX_CHARS
        return text.strip()[:limit], slot

    def write(self, day: int, args: object) -> tuple[str, bool]:
        """Apply one write_note call made on `day`. Returns (reply, invalid)."""
        parsed = self.parse(args)
        if parsed is None:
            return NOTE_USAGE, True
        text, slot = parsed
        if slot == "plan":
            self.plan = f"Day {day}: {text}"
            return "Plan saved.", False
        stamp = f"Day {day}: "
        if sum(n.startswith(stamp) for n in self.all_notes) >= MAX_NOTES_PER_DAY:
            return NOTES_PER_DAY_USED, True
        self.notes = [*self.notes, stamp + text][-self.max_notes :]
        self.all_notes.append(stamp + text)
        return "Noted.", False

    def read(self, args: object) -> tuple[str, bool]:
        """Apply one read_notes call. Returns (reply, invalid). A reply holds whole days of notes,
        oldest first, up to `NOTES_REPLY_MAX_CHARS` characters, and says where to ask again; one
        day's notes always fit (`MAX_NOTES_PER_DAY`)."""
        rng = day_range(args, 0, 10**9)
        if rng is None:
            return READ_NOTES_USAGE, True
        a, b = rng
        picked = [(_note_day(n), n) for n in self.all_notes if a <= _note_day(n) <= b]
        plan = f"Your plan: {self.plan}" if self.plan else "Your plan: (none yet)"
        if not picked:
            return f"{plan}\nYour notes: none", False
        budget = NOTES_REPLY_MAX_CHARS - len(plan) - 300  # room for the header
        shown: list[str] = []
        size, i = 0, 0
        while i < len(picked):
            day = picked[i][0]
            block = [f"- {n}" for d, n in picked[i:] if d == day]
            n_chars = sum(len(x) + 1 for x in block)
            if shown and size + n_chars > budget:
                break
            shown += block
            size, i = size + n_chars, i + len(block)
        head = f"Your notes, days {picked[0][0]}-{picked[i - 1][0]} (oldest first"
        if i < len(picked):
            head += (
                f"; one reply holds at most {NOTES_REPLY_MAX_CHARS:,} characters, so ask again "
                f"from day {picked[i][0]} for the rest"
            )
        return "\n".join([plan, head + "):", *shown]), False


def _note_day(note: str) -> int:
    """The day a stored note ("Day N: ...") was written."""
    return int(note.split(":", 1)[0][4:])


def memory_block(notes: list[str], plan: str) -> str:
    lines = [f"Your plan: {plan}" if plan else "Your plan: (none yet)"]
    if notes:
        lines.append("Your notes (oldest first):")
        lines += [f"- {n}" for n in notes]
    else:
        lines.append("Your notes: (none yet)")
    return "\n".join(lines)
