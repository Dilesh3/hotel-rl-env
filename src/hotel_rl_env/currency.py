"""Rupee formatting: every amount the agent, the viewer or a report shows.

Indian digit grouping puts the first comma after three digits and every later one after two
(₹1,23,456). The sign goes before the symbol (-₹5,000); an amount that rounds to zero has none.
"""

from __future__ import annotations

CURRENCY = "₹"


def group_indian(n: int) -> str:
    """A non-negative integer with Indian digit grouping: 123456 -> '1,23,456'."""
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    pairs = []
    while len(head) > 2:
        pairs.insert(0, head[-2:])
        head = head[:-2]
    return ",".join([head, *pairs, tail])


def rupees(x: float, paise: bool = False) -> str:
    """₹7,500, or ₹1,234.50 with paise; negative amounts as -₹5,000."""
    amount_paise = round(abs(float(x)) * 100)
    if not paise:
        amount_paise = round(amount_paise / 100) * 100
    sign = "-" if x < 0 and amount_paise else ""
    whole, frac = divmod(amount_paise, 100)
    body = group_indian(whole) + (f".{frac:02d}" if paise else "")
    return f"{sign}{CURRENCY}{body}"
