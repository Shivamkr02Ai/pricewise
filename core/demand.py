"""Simple festival / seasonality flag.

Dates are approximate and must be refreshed every year.
"""
from __future__ import annotations

from datetime import date
from typing import Optional, Tuple

FESTIVALS = [
    ("Holi", date(2026, 3, 4)),
    ("Eid al-Fitr", date(2026, 3, 20)),
    ("Eid al-Adha", date(2026, 5, 27)),
    ("Raksha Bandhan", date(2026, 8, 28)),
    ("Ganesh Chaturthi", date(2026, 9, 14)),
    ("Navratri", date(2026, 10, 11)),
    ("Dussehra", date(2026, 10, 20)),
    ("Diwali", date(2026, 11, 8)),
    ("Christmas", date(2026, 12, 25)),
    ("New Year", date(2027, 1, 1)),
    ("Makar Sankranti", date(2027, 1, 14)),
]


def nearest_festival(ref: date, window_days: int = 14) -> Optional[Tuple[str, int]]:
    """(name, days away) of the next festival within the window, else None."""
    best: Optional[Tuple[str, int]] = None
    for name, day in FESTIVALS:
        gap = (day - ref).days
        if 0 <= gap <= window_days and (best is None or gap < best[1]):
            best = (name, gap)
    return best
