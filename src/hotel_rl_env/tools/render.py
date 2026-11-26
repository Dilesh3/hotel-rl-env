"""Text renderers: what the agent reads for each lookup, the hotel facts and the flash report.

They take the simulation's `view_*` dicts and never touch the simulation itself.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from hotel_rl_env.currency import rupees
from hotel_rl_env.sim.labour import FTE_TEXT

BRIEFING_FOOTER = (
    "Tools: lookups (get_forecast, get_performance, get_operations, read_inbox) and decisions, "
    "then end_day."
)


def money(x: float) -> str:
    """₹1,234 from ₹100 up, ₹12.50 below; negative amounts as -₹5."""
    return rupees(x, paise=abs(x) < 100)


def price(x: float) -> str:
    """A rate: ₹7,500, or ₹7,500.50 when it has paise."""
    return rupees(x, paise=not float(x).is_integer())


def pct(x: float | None, nd: int = 0) -> str:
    return "n/a" if x is None else f"{100 * x:.{nd}f}%"


def call_json(tool: str, args: dict[str, Any]) -> str:
    """A ready-to-copy tool call."""
    return json.dumps({"tool": tool, "args": args})


def ranges(values: Sequence[Any], first: int, fmt: Any) -> str:
    """Runs of equal values from night `first` on: 'nights 0-9 ₹7,000, night 10 ₹7,500'."""
    out: list[str] = []
    start = first
    for n in range(first, len(values) + 1):
        if n == len(values) or values[n] != values[start]:
            span = f"night {start}" if start == n - 1 else f"nights {start}-{n - 1}"
            out.append(f"{span}{fmt(values[start])}")
            start = n
    return ", ".join(out)


def _signed(x: int) -> str:
    return f"{x:+d}"


# ------------------------------------------------------------------ get_forecast


def render_forecast(d: dict) -> str:
    rooms = ", ".join(f"{t} {n}" for t, n in d["rooms_in_service"].items())
    lines = [
        f"Forecast (day {d['day']}). demand = unconstrained room demand for the night: rooms on "
        "the books + group-block rooms not yet released + bookings expected still to come at "
        f"market price; {d['forecast_basis']}; typical error ±{d['forecast_error_pct']}%. "
        f"Rooms in service today: {rooms}. Books = on the books by segment "
        "(leisure/corporate/group) and uncut group-block rooms; pickup = change in rooms on the "
        "books over the last 1 and 7 days; LY = the same night last year.",
        "night weekday | BAR premium | comp median, comps sold out | books L/C/G block | "
        "pickup 1d 7d | LY occ ADR | demand to_come occ | overbook",
    ]
    for r in d["nights"]:
        b = r["on_books"]
        ly = r["last_year"]
        ly_txt = f"{pct(ly['occupancy'])} {price(ly['adr'])}" if ly else "n/a"
        lines.append(
            f"{r['night']} {r['weekday'][:3]} | {price(r['bar'])} {price(r['premium'])} | "
            f"{price(r['comp_rate'])} {r['comps_sold_out']} | "
            f"{b['leisure']}/{b['corporate']}/{b['group']} {r['group_block_rooms']} | "
            f"{_signed(r['pickup_1d'])} {_signed(r['pickup_7d'])} | {ly_txt} | "
            f"{r['forecast_demand']:g} {r['forecast_to_come']:g} "
            f"{pct(r['forecast_occupancy'])} | {r['overbook_limit']}"
        )
    return "\n".join(lines)


# ------------------------------------------------------------------ get_performance


def _survey(s: dict) -> str:
    if not s["responses"]:
        return "no responses"
    return (
        f"{s['responses']} responses, clean {s['clean']:g}, condition {s['condition']:g}, "
        f"service {s['service']:g}, value {s['value']:g}"
    )


def _last_season(ls: dict) -> list[str]:
    curve = ", ".join(f"{lead}d {v:.2f}" for lead, v in ls["pickup_curve"].items())
    canc = []
    for seg, rows in ls["cancellations"].items():
        cells = ", ".join(
            f"{bucket}: {pct(r['cancel_rate'])} cancel, {pct(r['no_show_rate'], 1)} no-show "
            f"({r['bookings']})"
            for bucket, r in rows.items()
        )
        canc.append(f"  {seg} by lead (days): {cells}")
    by_out = ls.get("wash_by_days_out") or {"3": ls["late_wash"]}
    wash = "; ".join(
        ("on the arrival day" if k == "0" else f"{k}d out")
        + " "
        + ", ".join(f"{seg} {pct(v, 1)}" for seg, v in segs.items())
        for k, segs in by_out.items()
    )
    g = ls["group_wash"]
    m = ls["marketing"]
    return [
        "Last season (the same season last year, no short-notice shocks):",
        f"  booking curve (share of a night's final rooms on the books by lead): {curve}",
        *canc,
        "  wash by days out (on the books that many days before arrival, then cancelled or "
        f"no-show; on the arrival day only no-shows): {wash}",
        f"  group wash: {g['blocks']} blocks, {g['room_nights_picked']} of "
        f"{g['room_nights_blocked']} room-nights picked up (wash {pct(g['wash'], 1)})",
        f"  marketing spend: {money(m['total'])} ({money(m['daily_mean'])}/day)",
        *(
            [
                f"  maintenance: {ls['maintenance']['breakdowns']} breakdowns, maintenance "
                f"work (coverage floor plus repairs, PM excluded) "
                f"{ls['maintenance']['repair_shifts_per_day']:g} shifts/day"
            ]
            if "maintenance" in ls
            else []
        ),
    ]


def render_performance(d: dict) -> str:
    lines = [
        f"Performance (day {d['day']}), closed nights: occupancy, ADR, RevPAR; comp set "
        "occupancy and MPI/ARI/RGI (they arrive 7 days behind, '-' until then); revenue, costs, "
        "profit; shoppers > bookings (conversion) by segment for requests made that day; "
        "cancellations, no-shows, walks, upgrades; survey averages (1-5).",
        "night weekday | occ ADR RevPAR | comp occ MPI ARI RGI | revenue costs profit | "
        "leisure | corporate | canc no-show walks upg | survey",
    ]
    totals: dict[str, float] = {}
    for r in d["nights"]:
        c = r["comp"]
        comp = f"{pct(c['comp_occupancy'])} {c['mpi']} {c['ari']} {c['rgi']}" if c else "- - - -"
        conv = " | ".join(
            f"{v['shoppers']}>{v['bookings']} ({pct(v['conversion'])})"
            for v in r["conversion"].values()
        )
        lines.append(
            f"{r['night']} {r['weekday'][:3]} | {pct(r['occupancy'], 1)} {price(r['adr'])} "
            f"{price(r['revpar'])} | {comp} | {money(r['revenue'])} {money(r['costs'])} "
            f"{money(r['profit'])} | {conv} | {r['cancellations']} {r['no_shows']} "
            f"{r['walks']} {r['upgrades']} | {_survey(r['survey'])}"
        )
        for k, v in r["lines"].items():
            totals[k] = totals.get(k, 0.0) + v
    if not d["nights"]:
        lines.append("(no closed nights yet)")
    else:
        lines.append(
            "Lines over these nights: " + ", ".join(f"{k} {money(v)}" for k, v in totals.items())
        )
    s = d["season_to_date"]
    lines.append(
        f"Season to date: revenue {money(s['revenue'])}, costs {money(s['costs'])}, "
        f"profit {money(s['profit'])}."
    )
    if d["last_season"]:
        lines += _last_season(d["last_season"])
    return "\n".join(lines)


# ------------------------------------------------------------------ get_operations


def render_operations(d: dict) -> str:
    lines = [
        f"Operations (day {d['day']}). Headcount in FTE ({FTE_TEXT}); pending = hires in the "
        "pipeline with their start days. Need = the service standard's work in FTE, from on the "
        "books plus the forecast; maintenance need is the recent mean of maintenance work, the "
        "coverage floor plus repairs (PM excluded; last season's mean until a week has closed). "
        "Premium hours = work beyond capacity "
        "(overtime, agency staff, contractors) over the last 7 days.",
    ]
    for k, v in d["departments"].items():
        need = (
            f"need mean {v['need_mean_fte']:g} FTE, peak {v['need_peak_fte']:g} FTE"
            if v["need_mean_fte"] is not None
            else "need n/a"
        )
        line = (
            f"{k}: {headcount_text(v['approved'], v['filled'], v['pending_start_days'])}; "
            f"capacity {v['capacity_shifts_per_day']:g} shifts/day; {need}; premium hours "
            f"{v['premium_hours_7d']:g} h ({money(v['premium_cost_7d'])}); wage "
            f"{price(v['wage_hourly'])}/h"
        )
        by_night = v["need_shifts_by_night"]
        if k != "maintenance" and by_night:
            first = next(iter(by_night))
            line += f"; need by night from night {first} (shifts/day): " + " ".join(
                f"{x:g}" for x in by_night.values()
            )
        if "pm_shifts_to_stay_current" in v:
            line += (
                f"; PM to keep every room current: {v['pm_shifts_to_stay_current']:g} shifts/day"
            )
        lines.append(line)
    r = d["rooms"]
    ooo = ", ".join(
        f"{o['room']} ({o['tier'] + ', ' if o['tier'] else ''}{o['repair_hours_left']:g} h left, "
        f"back day {o['expected_return_day']})"
        for o in r["out_of_order"]
    )
    rooms = ", ".join(f"{t} {n}" for t, n in r["in_service"].items())
    lines.append(
        f"Rooms in service: {rooms}. Out of order: {len(r['out_of_order'])}"
        + (f" ({ooo})" if ooo else "")
        + f"; open work orders {r['open_work_orders']}. PM overdue (over "
        f"{r['pm_overdue_days']} days since the last PM): {r['pm_overdue']} rooms "
        f"({r['pm_overdue_at_start']} at the start of the season)."
    )
    return "\n".join(lines)


# ------------------------------------------------------------------ read_inbox

_AMOUNT = {
    "counter": "counter (needs amount: a rate per room-night above the offered rate)",
    "refund": "refund (needs amount)",
}


def render_inbox(d: dict) -> str:
    lines = [f"Inbox (day {d['day']}): {len(d['open'])} open."]
    for ev in d["open"]:
        opts = " | ".join(_AMOUNT.get(str(o), str(o)) for o in ev["options"])
        extra = ""
        if ev["type"] == "complaint" and "stay_value" in ev["params"]:
            extra = f" Refunds up to the stay's value {money(ev['params']['stay_value'])}."
        lines.append(
            f"[{ev['id']}] {ev['type']}, answer by end of day {ev['answer_by_day']} "
            f"(unanswered: {ev['default_option']}): {ev['text']}{extra}"
        )
        lines.append(f"  options: {opts}")
        ex = ev["example"]
        lines.append(f"  example: {call_json(ex['tool'], ex['args'])}")
    if d["info"]:
        lines.append("News: " + " ".join(f"[{i['id']}] {i['text']}" for i in d["info"]))
    return "\n".join(lines)


# ------------------------------------------------------------------ the flash report


def _vs(now: float, ly: float | None, fmt: Any) -> str:
    return fmt(now) + (f" (last year {fmt(ly)})" if ly is not None else "")


def _pace(p: dict) -> str:
    ly = p["last_year_same_lead"]
    txt = f"next {p['nights']} nights {p['on_books']} room-nights on the books"
    if ly is None:
        return txt + " (last year n/a)"
    diff = f", {(p['on_books'] - ly) / ly:+.0%}" if ly else ""
    return txt + f" vs {ly} last year at the same lead{diff}"


def _comments(c: dict[str, int]) -> str:
    return ", ".join(f'"{k}"' + (f" x{v}" if v > 1 else "") for k, v in c.items())


def render_briefing(d: dict) -> str:
    """The morning flash report."""
    t = d["day"]
    when = d["weekday"] + (f", {d['date']}" if d.get("date") else "")
    lines = [f"Day {t} ({when}), {d['days_remaining']} days left in the season."]
    y = d["yesterday"]
    if y is None:
        lines.append("Yesterday: no night closed yet; the season starts tonight.")
        lines.append("Staffing: no night closed yet.")
    else:
        ly = y["last_year"] or {}
        lines.append(
            f"Yesterday (night {y['night']}): occupancy "
            f"{_vs(y['occupancy'], ly.get('occupancy'), lambda x: pct(x, 1))}, ADR "
            f"{_vs(y['adr'], ly.get('adr'), price)} against a comp-set rate of "
            f"{price(y['comp_rate'])}, RevPAR {_vs(y['revpar'], ly.get('revpar'), price)}."
        )
        lines.append(
            "  Revenue and costs by line: "
            + ", ".join(f"{k} {money(v)}" for k, v in y["lines"].items())
            + f"; revenue {money(y['revenue'])}, costs {money(y['costs'])}, profit "
            f"{money(y['profit'])}."
        )
        walks = f"walks {y['walks']}"
        if y["walks"]:
            walks += (
                f" (relocation in the walk_costs line; {money(y['walk_terminal_value'])} of "
                "terminal guest value)"
            )
        lines.append(
            f"  Cancellations {y['cancellations']}, no-shows {y['no_shows']}, {walks}, "
            f"upgrades {y['upgrades']}."
        )
        staff = []
        for k, s in y["staffing"].items():
            txt = (
                f"{k} work {s['work_shifts']:g} of {s['capacity_shifts']:g} shifts, premium "
                f"{s['premium_hours']:g} h ({money(s['premium_cost'])})"
            )
            if "pm_visits" in s:
                txt += f", PM visits {s['pm_visits']}"
            staff.append(txt)
        lines.append(
            "Staffing yesterday (the standard's work against in-house capacity): "
            + "; ".join(staff)
            + "."
        )
    td = d["today"]
    lines.append(
        f"Today: arrivals {td['arrivals']}, departures {td['departures']}, stayovers "
        f"{td['stayovers']}."
    )
    new_ooo = f" ({y['new_out_of_order']} new yesterday)" if y else ""
    lines.append(f"Out of order: {d['out_of_order']} rooms{new_ooo}.")
    p = d["pace"]
    lines.append(f"Pace: {_pace(p['next_7'])}; {_pace(p['next_30'])}.")
    if y is None or not y["survey"]["responses"]:
        lines.append("Survey: no responses yesterday.")
    else:
        s = y["survey"]
        lines.append(
            f"Survey (night {y['night']}): {_survey(s)}; comments {_comments(s['comments'])}."
        )
    ib = d["inbox"]
    due_t = ", ".join(ib["due_today"]) or "none"
    due_m = ", ".join(ib["due_tomorrow"]) or "none"
    lines.append(
        f"Inbox: {ib['open']} open; due today {due_t}; due tomorrow {due_m} (read_inbox for "
        "options)."
    )
    for ev in ib["new"]:
        lines.append(
            f"  New [{ev['id']}] {ev['type']} (answer by end of day {ev['answer_by_day']}): "
            f"{ev['text']}"
        )
    for text in ib["news"]:
        lines.append(f"  News: {text}")
    lines.append(BRIEFING_FOOTER)
    return "\n".join(lines)


# ------------------------------------------------------------------ the hotel facts


def _gst_lines(tax: dict) -> list[str]:
    """The GST rule, or nothing while GST is off."""
    low, high = tax["gst_at_or_below"], tax["gst_above"]
    if not (low or high):
        return []
    return [
        f"GST: guests pay {pct(low)} on top of a night's tariff of {price(tax['gst_threshold'])} "
        f"or less and {pct(high)} on a higher tariff, and compare hotels by what they pay. "
        "BAR, the premium differential and the comp rates you see are tariffs before GST; "
        "revenue and commission are net of GST."
    ]


def render_hotel_facts(f: dict) -> str:
    """The standing facts and every mechanic the system prompt lists, with no strategy."""
    rooms = f["rooms"]
    lo, hi = f["bar_bounds"]
    c, ls, pr, g, term = (
        f["costs"],
        f["labour_standards"],
        f["pay_rules"],
        f["groups"],
        f["terminal"],
    )
    wages = ", ".join(
        f"{k} {money(pr['salary_monthly'][k])} a month ({price(v)}/h)"
        for k, v in pr["wage_hourly"].items()
    )
    paid = (
        "In-house staff are salaried: they are paid for their full capacity whether or not there "
        "is work"
        if pr["paid_floor"] >= 1
        else "In-house staff are paid for the hours worked but at least "
        f"{pct(pr['paid_floor'])} of their capacity"
    )
    quits = ", ".join(f"{k} {pct(v)}" for k, v in pr["quits_annual"].items())
    comm = ", ".join(
        f"{seg} {pct(v)}" if v else f"{seg} none (direct)" for seg, v in f["commission"].items()
    )
    weights = term.get("score_weights")
    n_rooms = sum(rooms.values())
    start = f" ({f['start_date']})" if f.get("start_date") else ""
    repairs = "; ".join(
        f"{k} {pct(t['share'])}: {t['hours']:g} h, {money(t['parts'])}"
        for k, t in c["repair_tiers"].items()
        if t["share"] > 0
    )
    fl = {k: v * n_rooms for k, v in ls.get("floor_shifts_per_room", {}).items()}
    floors = (
        " Coverage work is also done every day: "
        f"{fl['housekeeping']:.1f} housekeeping shifts (public areas, linen room), "
        f"{fl['front_desk']:.1f} front-desk shifts (bell desk, guest relations) and "
        f"{fl['maintenance']:.1f} maintenance shifts (the shift engineer: generator, air "
        "conditioning, water plant)."
        if any(fl.values())
        else ""
    )
    walk_value = (
        term["walk_weight"]
        * (term["reference_score"] - term["walk_score"])
        * term["guest_star_value"]
    )
    overall = (
        f"{weights['clean']:g} x cleanliness + {weights['condition']:g} x room condition + "
        f"{weights['service']:g} x service"
        if weights
        else "cleanliness, room condition and service"
    )
    lines = [
        f"Hotel facts: {f['name']}, {sum(rooms.values())} rooms ("
        + ", ".join(f"{t} {n}" for t, n in rooms.items())
        + f"). The season has {f['horizon_days']} nights (0-{f['horizon_days'] - 1}); night 0 is "
        f"a {f['start_weekday']}{start}. Night numbers are day numbers; every night range is "
        "inclusive.",
        f"Prices: you set the best available rate (BAR) per night, {price(lo)}-{price(hi)}; "
        f"premium = BAR + {price(f['premium_differential'])}. A guest's rate is locked at "
        "booking: a price change applies to bookings made after it. Commission: "
        f"{comm}. Guests may cancel free of charge until the day before arrival (never on the "
        "day itself) and some do not show; a room cancelled before the arrival day can be "
        "resold to later bookers. Last season's rates are in get_performance.",
        *_gst_lines(f["tax"]),
        f"Overbooking: one hotel-wide limit per night, 0-{f['overbook_cap_rooms']} rooms; group "
        "rooms count within it. On arrival, standard guests without a room are upgraded into "
        "empty premium rooms first; anyone still without a room is walked to another hotel: we "
        f"pay the comp rate that night plus {money(c['walk_package'])} (transport and a goodwill "
        "amenity) and lose the "
        "night's revenue. One-night leisure guests are walked first; a walked multi-night guest "
        "returns the next night. Each walked guest also costs "
        f"{money_paise(walk_value)} of terminal guest value (see Season end).",
        "Forecast (get_forecast): demand is the unconstrained room demand for a night: rooms on "
        "the books + group-block rooms not yet released + the bookings expected still to come at "
        "market price, from the usual booking pattern at the starting marketing budget and the "
        "events the hotel knows of. It is independent of our prices and of changes to the "
        f"marketing budget; its typical error is ±{f['forecast_error_pct']}%.",
        "Automatic (department heads and HR): staff are scheduled to each day's work; "
        "repairs are made; preventive maintenance (PM) uses spare straight-time maintenance "
        "hours, most overdue rooms first; HR backfills quits up to the approved headcount. You "
        f"set the approved headcount per department in FTE ({pr['fte']}), "
        f"0-{f['headcount_max']}.",
        "The service standard's work is always done: housekeeping cleans every departure "
        f"({ls['clean_minutes_departure']:g} min) and every stayover "
        f"({ls['clean_minutes_stayover']:g} min); the front desk covers "
        f"{ls['front_desk_floor_shifts_per_day']:g} shifts a day (24/7) plus "
        f"{ls['front_desk_minutes_per_arrival']:g} min per arrival; maintenance makes every "
        f"repair, at most {ls['repair_hours_per_day']:g} h a day on one room. Repairs by kind "
        f"(share of breakdowns: hours, parts): {repairs}.{floors} A PM visit "
        f"takes {ls['pm_hours_per_visit']:g} h; a room is PM overdue after "
        f"{ls['pm_overdue_days']} days without one. Rooms wear with every occupied night; a PM "
        "visit restores a room to new, a repair does not. A worn room breaks down more often "
        "and its guests score its condition lower.",
        f"Pay: cost to company per FTE {wages}; the hourly wage is the monthly cost / (26 "
        f"working days x 8 h). {paid}; work beyond capacity is done at the premium rate, "
        f"{pr['premium_rate']:g}x the wage (overtime, contract labour, outside contractors).",
        f"Hiring: a hire starts {pr['hire_lead_days']} days after the requisition; recruiting "
        f"costs {money(pr['recruit_cost'])} per hire, charged at requisition and sunk if the "
        "hire is cancelled (nothing if the hire would start after the season). Lowering the "
        "approved headcount cancels pending hires first, then releases staff with "
        f"{pr['release_days_pay']:g} working days' pay each. Annual quit rates: {quits}.",
        f"Costs: {money(c['variable_per_occupied_room_night'])} per occupied room-night "
        f"(excluding labour); fixed {money(c['fixed_per_day'])} per day. Marketing: a daily "
        f"budget, 0-{money(f['marketing_max_daily'])}, spent every day.",
        "Groups: answer a request with accept, decline or one counter at a higher rate; a "
        "counter above the group's (unstated) maximum rate loses the group. A block needs "
        "standard rooms physically free on each night (rooms in service minus everything on the "
        "books and in blocks); the overbooking limit does not count. Block rooms not "
        f"picked up by the cut-off, {g['cutoff_days']} days before arrival, return to inventory; "
        f"a shortfall beyond {pct(g['attrition_allowance'])} of the block pays "
        f"{pct(g['attrition_damages'])} of the rate. Ancillary spend earns a "
        f"{pct(g['ancillary_margin'])} margin.",
        "Complaints: apologize, refund an amount, or ignore. An unresolved complaint counts in "
        f"the guest-satisfaction value at weight {term['complaint_weight']:g} with the whole "
        f"stay scored {term['complaint_score']:g}.",
        f"Guests: about {pct(f['survey_response_rate'])} answer the survey (1-5 per part). The "
        f"public online rating is {f['public_rating']:.2f} (display only).",
        "Season end: the score is season profit + a terminal value. Guest satisfaction: for "
        "every stay of the season (guests still in house included), (the stay's expected "
        f"overall score - {term['reference_score']:g}) x {money_paise(term['guest_star_value'])} "
        f"per guest-star, where the overall score is {overall} (value for money is not part of "
        f"it); a walked guest counts at weight {term['walk_weight']:g} with score "
        f"{term['walk_score']:g}. Rooms: each room PM overdue at the end beyond the number at "
        f"the start costs {money_paise(term['pm_visit_cost'])} (one PM visit at the "
        "straight-time wage), and each one fewer earns it. Open inbox items expire at season "
        "end with their unanswered default before the terminal value is computed.",
    ]
    extra = []
    if f["contracted_groups"]:
        extra.append("contracted groups on the books: " + ", ".join(f["contracted_groups"]))
    if f["citywides"]:
        extra.append(
            "citywide events: "
            + ", ".join(
                f"{cw['name']} (nights {min(cw['nights'])}-{max(cw['nights'])})"
                for cw in f["citywides"]
            )
        )
    if extra:
        lines.append("Known at the start: " + "; ".join(extra) + ".")
    return "\n".join(lines)


def headcount_text(approved: int, filled: int, pending: list[int]) -> str:
    """'approved 5, filled 4, pending 1 (start days 3)': a department's headcount line."""
    starts = f" (start days {', '.join(str(x) for x in pending)})" if pending else ""
    return f"approved {approved}, filled {filled}, pending {len(pending)}{starts}"


def money_paise(x: float) -> str:
    """Always with paise: ₹117.79, ₹1,234.50."""
    return rupees(x, paise=True)
