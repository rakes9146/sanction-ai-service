"""
dates.py - listed dates of birth are not always full dates ("1960", "circa 1960", "1960 to 1965", "1960-03").

Every date is read as the PERIOD it can mean. Two dates agree when their periods overlap. Text that cannot be read gives
no period, and a comparison without a period is never a mismatch.
"""
from __future__ import annotations

import calendar
import re
from datetime import date
from typing import Optional

Period = tuple[date, date]

_SINGLE = re.compile(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$")
_RANGE = re.compile(r"^(.+?)\s+to\s+(.+)$")
_CIRCA = re.compile(r"^(?:circa|approximately|approx\.?|about)\s+(.+)$")


def period(text: Optional[str], circa_margin_years: int) -> Optional[Period]:
    """The first and last day the text can mean, or None when it cannot be read."""
    value = " ".join(str(text or "").lower().split())
    approximate = _CIRCA.match(value)
    if approximate:
        inner = period(approximate.group(1), circa_margin_years)
        if inner is None:
            return None
        return _shift(inner[0], -circa_margin_years), _shift(inner[1], circa_margin_years)
    span = _RANGE.match(value)
    if span:
        first, last = period(span.group(1), circa_margin_years), period(span.group(2), circa_margin_years)
        return (first[0], last[1]) if first and last else None
    single = _SINGLE.match(value)
    if not single:
        return None
    year, month, day = (int(g) if g else None for g in single.groups())
    try:
        start = date(year, month or 1, day or 1)
        end_month = month or 12
        return start, date(year, end_month, day or calendar.monthrange(year, end_month)[1])
    except ValueError:
        return None


def overlap(a: Period, b: Period) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def _shift(day: date, years: int) -> date:
    year = min(max(day.year + years, date.min.year), date.max.year)
    return day.replace(year=year, day=min(day.day, calendar.monthrange(year, day.month)[1]))
