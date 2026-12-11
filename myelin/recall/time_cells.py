"""Hippocampal time cells — temporal context encoding and retrieval bias.

Neuroscience basis: Time cells in the hippocampus fire at specific
temporal offsets, giving memories a position on a mental timeline.
During recall, temporal context cues activate time cells that bias
retrieval toward memories encoded at the matching time point.

Here we parse temporal expressions from queries ("5 days ago",
"last Tuesday", "two weeks ago", "yesterday", "last month") and resolve
them to absolute date ranges.  Memories whose timestamps fall in the
range receive a boost during re-ranking.

References:
    MacDonald, C. J. et al. (2011). Hippocampal "time cells" bridge
        the gap in memory for discontiguous events. Neuron, 71(4).
    Eichenbaum, H. (2014). Time cells in the hippocampus: a new
        dimension for mapping memories. Nature Reviews Neuroscience, 15.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime, timedelta

# Word-to-number mapping for temporal expressions
_WORD_NUMBERS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}

_WEEKDAYS: dict[str, int] = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

_MONTHS: dict[str, int] = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

# Build regex component for number-or-word
_NUM_OR_WORD = r"(\d+|" + "|".join(_WORD_NUMBERS.keys()) + r")"

# Compile patterns — order matters: first match wins
_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(rf"{_NUM_OR_WORD}\s+days?\s+ago", re.IGNORECASE), "days"),
    (re.compile(rf"{_NUM_OR_WORD}\s+weeks?\s+ago", re.IGNORECASE), "weeks"),
    (re.compile(rf"{_NUM_OR_WORD}\s+months?\s+ago", re.IGNORECASE), "months"),
    (re.compile(r"\byesterday\b", re.IGNORECASE), "yesterday"),
    (re.compile(r"\blast\s+week\b", re.IGNORECASE), "last_week"),
    (re.compile(r"\blast\s+month\b", re.IGNORECASE), "last_month"),
    (
        re.compile(
            r"last\s+(" + "|".join(_WEEKDAYS.keys()) + r")",
            re.IGNORECASE,
        ),
        "last_weekday",
    ),
    (
        re.compile(
            r"\b(?:in|during|last)\s+(" + "|".join(_MONTHS.keys()) + r")\b",
            re.IGNORECASE,
        ),
        "named_month",
    ),
]

# Subset: only relative expressions that can be resolved from "now"
# (X ago, last weekday).  Named months require the correct year context
# and should NOT trigger auto-inference of a reference date.
_RELATIVE_PATTERNS = [p for p, u in _PATTERNS if u != "named_month"]


def has_relative_temporal_expression(query: str) -> bool:
    """Check if *query* contains a relative temporal expression.

    Only matches expressions that can be resolved from the current date
    (e.g. "3 days ago", "last Tuesday", "yesterday", "last week").  Named
    months ("in June") are excluded because they require calendar-year context.
    """
    return any(p.search(query) for p in _RELATIVE_PATTERNS)


def _parse_number(s: str) -> int:
    """Convert a numeric string or word to int."""
    s_lower = s.lower().strip()
    if s_lower in _WORD_NUMBERS:
        return _WORD_NUMBERS[s_lower]
    return int(s)


def parse_temporal_reference(
    query: str,
    reference_date: datetime,
) -> tuple[datetime, datetime] | None:
    """Extract a temporal expression from *query* and resolve to a date range.

    Returns (start, end) inclusive datetime range, or None if no temporal
    expression is found.  The range includes a buffer for imprecision.
    """
    for pattern, unit in _PATTERNS:
        m = pattern.search(query)
        if m:
            return _RESOLVE[unit](m, reference_date)
    return None


Period = tuple[datetime, datetime]


def _days_ago(m: re.Match[str], reference_date: datetime) -> Period:
    center = reference_date - timedelta(days=_parse_number(m.group(1)))
    return (center - timedelta(days=1), center + timedelta(days=1))


def _weeks_ago(m: re.Match[str], reference_date: datetime) -> Period:
    center = reference_date - timedelta(weeks=_parse_number(m.group(1)))
    return (center - timedelta(days=3), center + timedelta(days=3))


def _months_ago(m: re.Match[str], reference_date: datetime) -> Period:
    center = reference_date - timedelta(days=30 * _parse_number(m.group(1)))
    return (center - timedelta(days=7), center + timedelta(days=7))


def _midnight(day: datetime) -> datetime:
    return day.replace(hour=0, minute=0, second=0, microsecond=0)


def _yesterday(m: re.Match[str], reference_date: datetime) -> Period:
    # Exactly the previous local day.  ("N days ago" keeps a one-day margin:
    # people count days loosely, but not this.)
    day = _midnight(reference_date) - timedelta(days=1)
    return (day, day)


def _last_week(m: re.Match[str], reference_date: datetime) -> Period:
    # Previous calendar week, Monday to Sunday
    today = _midnight(reference_date)
    this_monday = today - timedelta(days=today.weekday())
    return (this_monday - timedelta(days=7), this_monday - timedelta(days=1))


def _last_month(m: re.Match[str], reference_date: datetime) -> Period:
    # Previous calendar month
    last_day = _midnight(reference_date).replace(day=1) - timedelta(days=1)
    return (last_day.replace(day=1), last_day)


def _last_weekday(m: re.Match[str], reference_date: datetime) -> Period:
    target_weekday = _WEEKDAYS[m.group(1).lower()]
    days_back = (reference_date.weekday() - target_weekday) % 7
    if days_back == 0:
        days_back = 7  # "last Tuesday" when today is Tuesday → 7 days ago
    target = reference_date - timedelta(days=days_back)
    return (target - timedelta(days=1), target + timedelta(days=1))


def _named_month(m: re.Match[str], reference_date: datetime) -> Period:
    month_num = _MONTHS[m.group(1).lower()]
    # Use the reference year; if the month is after the reference
    # month, assume the previous year
    year = reference_date.year
    if month_num >= reference_date.month:
        year -= 1
    start = datetime(year, month_num, 1)
    # Last day of month
    if month_num == 12:
        end = datetime(year + 1, 1, 1) - timedelta(days=1)
    else:
        end = datetime(year, month_num + 1, 1) - timedelta(days=1)
    return (start, end)


# What each kind of expression in _PATTERNS resolves to.
_RESOLVE: dict[str, Callable[[re.Match[str], datetime], Period]] = {
    "days": _days_ago,
    "weeks": _weeks_ago,
    "months": _months_ago,
    "yesterday": _yesterday,
    "last_week": _last_week,
    "last_month": _last_month,
    "last_weekday": _last_weekday,
    "named_month": _named_month,
}


def naive_local(dt: datetime) -> datetime:
    """Wall-clock time on this machine, without tzinfo.

    People ask "what did we decide yesterday" in their own timezone, so days
    are local days.  An aware datetime is converted to the machine's local
    time; a naive one (a date tag, a caller-supplied reference date) is taken
    to be local already.
    """
    if dt.tzinfo is None:
        return dt
    return dt.astimezone().replace(tzinfo=None)


def memory_day(tags: list[str], created_at: datetime) -> datetime:
    """Day a memory belongs to: an explicit date tag, else the day it was stored.

    Benchmarks and imports tag memories with the date of the original
    conversation (``YYYY/MM/DD``); ordinary memories carry no such tag and
    are dated by the local day of ``created_at``.
    """
    for tag in tags:
        tagged = parse_session_date(tag)
        if tagged is not None:
            return tagged
    return naive_local(created_at).replace(hour=0, minute=0, second=0, microsecond=0)


def parse_session_date(date_str: str) -> datetime | None:
    """Parse a session date string like ``'2023/05/20 (Sat) 02:21'``.

    Only the date part is extracted — time-of-day is discarded for
    day-level temporal matching.
    """
    try:
        return datetime.strptime(date_str.split("(")[0].strip(), "%Y/%m/%d")
    except (ValueError, IndexError):
        return None


def recency_boost(session_ordinal: int, ref_ordinal: int, half_life_days: int) -> float:
    """Compute a soft recency multiplier based on age relative to reference.

    Uses an exponential decay: newer memories get a larger boost.
    The half-life controls how quickly the boost decays with age.

    Returns a value in (0, 1] where 1.0 = same day as reference,
    0.5 = half_life_days old, 0.25 = 2x half_life_days old, etc.

    This mirrors the temporal context model (Howard & Kahana, 2002):
    recent memories have higher baseline accessibility, fading
    continuously rather than as a step function.
    """
    if half_life_days <= 0:
        return 0.0
    age_days = max(ref_ordinal - session_ordinal, 0)
    # Exponential decay: 2^(-age/half_life)
    return float(2.0 ** (-age_days / half_life_days))
