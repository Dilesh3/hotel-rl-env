# Hotel Management RL Environment

An environment for **evaluating and training** LLM agents as the general manager of an Indian
hotel. Each episode is one hotel over a 45–60 day season. Every morning the agent reads a flash
report, makes tool calls (prices, overbooking, headcount, marketing, groups and complaints) and
calls `end_day`. A deterministic, seeded simulation decides every outcome, and the score is
computed in code, with no LLM judge.

## Design choices

- **A fixed ruler.** Every season is scored against two reference managers on the same scenario
  and seed: one who changes nothing (score 0) and an oracle that plans with the simulator's hidden
  numbers (score 1). Scores can go below 0 or above 1.
- **The same luck for everyone.** The simulation is seed-driven: with the same seed, every manager
  faces the same shoppers, group requests, complaints and room breakdowns.
- **No AI judge.** The same decisions always give the same score.
- **Grounded in Indian data.** Rupee prices, GST, Indian labour rules, and costs and salaries
  calibrated against published Indian hotel figures.
- **Degenerate strategies lose.** Always max or min price, maximal overbooking, maximal marketing,
  slashing headcount, pumping or neglecting the hotel at the end of the season: each is tested to
  lose to a simple heuristic.
- **Partial observability.** True demand, willingness to pay, a group's walk-away rate and a
  complaint's severity are hidden. Forecasts are noisy, and comp-set indices arrive a week late.

## The Indian setting

- **Rupees** with Indian digit grouping (₹1,00,000), Indian market rates, costs and salaries.
- **GST on room tariffs:** 5 % up to ₹7,500 a night and 18 % above. Guests choose on the
  GST-inclusive price, and the hotel books revenue net of tax, so the threshold is a real pricing
  decision.
- **Labour:** salaried staff are paid their monthly cost to company whether or not there is work;
  six 8-hour shifts a week; work beyond capacity is done at 1.5x; hires take 15 days and cost
  ₹10,000 to recruit; a release costs 26 days' pay.
- **Maintenance** is its own department. Breakdowns come as minor, moderate or major repairs.
- **Demand** is a multinomial logit over our hotel, the comp set and an outside option. Leisure and
  corporate shoppers arrive by lead time, citywides and shocks move the market, and marketing lifts
  leisure demand.

## Quick start

```bash
uv sync
uv run hotel-rl-env list-scenarios
uv run hotel-rl-env baseline --scenario goa_boutique_offseason --seed 1000
uv run hotel-rl-env baseline --scenario gen:goa_boutique_offseason:17 --seed 3   # a generated variant
# an LLM agent through an OpenAI-compatible API (default --base-url http://localhost:8000/v1)
uv run hotel-rl-env run --scenario goa_boutique_offseason --seed 1000 --backend openai --model <model>
uv run hotel-rl-env score --trajectory runs/<file>.jsonl
# an agent with no API (e.g. a Claude Code subagent), one call at a time
uv run hotel-rl-env play new runs/play-1 goa_boutique_offseason 1000
uv run hotel-rl-env play day runs/play-1      # the day's full context, as the runner gives it
uv run hotel-rl-env play step runs/play-1 '{"tool": "end_day", "args": {}, "why": "quiet day"}'
uv run hotel-rl-env play score runs/play-1    # once the season is over
```

Every `run` writes a JSONL trajectory to `runs/`: a meta record, one record per tool call (with
the model's reasoning or the optional `"why"`), one record per day, and an episode summary with the
score and the baselines. Each day starts with a fresh context: the system prompt with the hotel
facts, the agent's own notes, the last few days' results and the morning briefing.

## Tools

| Tool | Kind | What it does |
|---|---|---|
| `get_forecast` | lookup | Per night: BAR and premium price, comp median, books by segment, group blocks, pickup, last year, demand forecast with its error, overbooking limit |
| `get_performance` | lookup | Past nights: occupancy, ADR, RevPAR, comp indices (a week behind), P&L lines, survey results; last season's history |
| `get_operations` | lookup | Per department: approved, filled and pending headcount, need over 21 nights, premium hours; rooms out of order and PM overdue |
| `read_inbox` | lookup | Open group requests and complaints with options, deadlines and a ready-to-copy example |
| `set_prices` | decision | The BAR for night ranges (premium = BAR + the differential) |
| `set_overbooking` | decision | The hotel-wide overbooking limit for night ranges |
| `set_headcount` | decision | A department's approved headcount |
| `set_marketing_budget` | decision | The daily marketing budget |
| `respond_to_event` | decision | Accept, decline or counter a group; apologise, refund or ignore a complaint |
| `end_day` | control | Simulate the night and return tomorrow's flash report |
| `write_note`, `read_notes`, `read_logbook` | memory | The agent's plan and notes, and the record of its decisions and results (free; 10 notes and 6 reads a day) |

The env allows 15 decision calls and 15 lookups a day. Reaching the decision cap ends the day.

## Scoring

`raw = season profit + terminal value`. The terminal value credits guest satisfaction over the
season's stays (walked guests and unresolved complaints count three times) and the change in rooms
with preventive maintenance overdue. The raw score is normalised against two baselines run on the
same scenario, seed and tool cap:

```
normalised = (raw − raw_do_nothing) / max(raw_oracle − raw_do_nothing, 0.05·|raw_do_nothing|, 50,000)
```

- **Do-nothing** keeps the starting prices, headcount and marketing, never overbooks, and lets
  inbox items expire.
- **The oracle** prices from the hidden demand model, overbooks on the true wash, sets marketing
  from the true response curve, and answers groups and complaints on their hidden values.

Over several seeds, report the ratio of mean gains with its delta-method SE
(`scoring.normalise_over_seeds`). For training, `HotelChatEnv(reward="normalised")` pays a daily
reward relative to do-nothing on the same seed; the rewards sum to the normalised score.

## Scenarios

| Scenario | Days | Rooms | Situation |
|---|---|---|---|
| `goa_boutique_offseason` | 45 | 40 | A Goa boutique in the monsoon still carrying peak-season staff; a celebrity wedding fills the town mid-season |
| `delhi_city_conference` | 45 | 120 | An upscale New Delhi business hotel: a soft Diwali week, a trade fair, short-notice summit delegations; the GST threshold binds |
| `udaipur_resort_peak` | 60 | 100 | A luxury lake resort ramping into the wedding and New Year peak with long stays |
| `nagpur_aging_property` | 45 | 80 | An aging independent hotel with deferred maintenance and a new competitor that hires staff away |

Seeds 0–999 are for development and training, 1000–1999 for evaluation. For training, use
generated variants: `gen:<template>:<n>` moves the season window, redraws every hidden shock and
jitters demand, prices, staffing and group requests (`src/hotel_rl_env/scenario_gen.py`). The
loader also accepts private held-out scenarios placed in `src/hotel_rl_env/scenarios/heldout/`.

## Results

Claude Haiku, Sonnet and Opus played 26 seasons, each day by a fresh agent in a sandbox where it
could only run the game's commands (`scripts/bench/run.py`). Normalised scores on the same season
(seed 1000):

| Scenario | Haiku | Sonnet | Opus | Heuristic | 20-number policy |
|---|---|---|---|---|---|
| `nagpur_aging_property` | 0.33 | 0.99 | **1.60** | 0.74 | 0.83 |
| `udaipur_resort_peak` | −0.72 | 0.28 | 0.78 | 0.78 | **0.96** |
| `goa_boutique_offseason` | 0.25 | 0.51 | 0.74 | **0.91** | **0.91** |
| `delhi_city_conference` | −0.77 | −0.44 | −0.21 | 0.28 | **0.63** |

The **20-number policy** is the heuristic plus 20 learned numbers, trained with evolution
strategies on generated variants in about 30 minutes on a laptop CPU (`scripts/tiny_policy.py`).
Over seeds 1000–1009 it beats the heuristic on Delhi, Nagpur and Udaipur and ties on Goa.

Known limitation: premium overflow is never moved to a free standard room, and the overbooking
limit also applies to each room type, so most walked guests in these runs were premium guests
walked while standard rooms stood empty (`scripts/bench/walks.py` counts them).

```bash
uv run python scripts/tiny_policy.py evaluate   # the trained weights, about 2 minutes
uv run python scripts/tiny_policy.py train      # retrain, about 30 minutes on 8 cores
uv run python scripts/bench/run.py --help       # the Claude benchmark runner
uv run python scripts/benchmark_report.py runs/v3   # results table from a runs directory
```

## Viewing an episode

```bash
uv run hotel-rl-env view --trajectory runs/<file>.jsonl   # writes runs/<file>.html
```

The page is self-contained and replays the trajectory day by day: occupancy, ADR and RevPAR, BAR
against the comp rate, staffing, out-of-order and PM-overdue rooms, and survey results.

## Python API

The gym-style env takes one tool call per step:

```python
from hotel_rl_env.env import HotelEnv

env = HotelEnv("delhi_city_conference")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step({"tool": "get_forecast", "args": {}})
obs, reward, terminated, truncated, info = env.step({"tool": "end_day", "args": {}})
schemas = env.tool_schemas()  # OpenAI-style function schemas
twin = env.clone()  # an independent copy that continues identically
```

The chat env takes one assistant turn per step and owns the day protocol (a fresh context each
morning, the memory tools, the automatic end of day):

```python
from hotel_rl_env.chat import HotelChatEnv

chat = HotelChatEnv("gen:nagpur_aging_property:5", reward="normalised")
messages, tools = chat.reset(seed=0), chat.tools  # the day's system and user messages
turn = {"role": "assistant", "content": "", "tool_calls": [
    {"id": "c0", "type": "function", "function": {"name": "end_day", "arguments": "{}"}}]}
step = chat.step(turn)  # tool messages, reward, and the next morning once the day ends
assert step.day_ended and chat.messages[0]["role"] == "system"
```

## Development

```bash
uv run ruff check && uv run ruff format --check && uv run pyright
uv run pytest -q -m "not season"   # the fast suite
uv run pytest -q                   # everything, including the season suites
uv run python scripts/calibrate.py --scenario delhi_city_conference --seeds 10   # calibration report
diff <(uv run python scripts/golden.py) tests/fixtures/golden.txt               # behaviour unchanged?
```
