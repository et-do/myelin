"""Counting what is stored: the numbers behind ``myelin stats``.

:func:`breakdown` works on the metadata of the stored chunks alone, so it
needs no store and loads nothing.  ``MemoryEngine.stats`` adds what the other
stores know (entities, pins, co-access links).
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from typing import Any

# Age in days below which a memory falls into each bucket; older ones are in
# the last.
_AGES = (("<7d", 7), ("7-30d", 30), ("30-90d", 90), ("90-365d", 365))
_OLDEST = ">1yr"


def breakdown(
    metadata: list[dict[str, Any]],
    *,
    now: datetime,
    max_idle_days: int,
    min_access_count: int,
) -> dict[str, Any]:
    """Count *metadata* by type, project, scope, region, access and age.

    ``decay_candidates`` is how many the next decay sweep would look at: not
    accessed for *max_idle_days* and recalled fewer than *min_access_count*
    times.  Projects and scopes are the ten most frequent.
    """
    by_type: Counter[str] = Counter()
    by_project: Counter[str] = Counter()
    by_scope: Counter[str] = Counter()
    by_region: Counter[str] = Counter()
    access = {"hot": 0, "lukewarm": 0, "cold": 0}
    age = {label: 0 for label, _ in _AGES} | {_OLDEST: 0}
    decay_candidates = 0

    for m in metadata:
        by_type[m.get("memory_type") or "unknown"] += 1
        by_project[m.get("project") or "(none)"] += 1
        by_scope[m.get("scope") or "(none)"] += 1
        by_region[m.get("ec_region") or "(none)"] += 1

        acc = int(m.get("access_count") or 0)
        access[_warmth(acc)] += 1
        age[_age_bucket(_days_since(m, "created_at", now))] += 1
        idle_days = _days_since(m, "last_accessed", now)
        if idle_days >= max_idle_days and acc < min_access_count:
            decay_candidates += 1

    return {
        "by_type": dict(by_type.most_common()),
        "by_project": dict(by_project.most_common(10)),
        "by_scope": dict(by_scope.most_common(10)),
        "by_region": dict(by_region.most_common()),
        "access": access,
        "age": age,
        "decay_candidates": decay_candidates,
    }


def _warmth(access_count: int) -> str:
    if access_count == 0:
        return "cold"
    if access_count == 1:
        return "lukewarm"
    return "hot"


def _age_bucket(days: int) -> str:
    for label, below in _AGES:
        if days < below:
            return label
    return _OLDEST


def _days_since(m: dict[str, Any], field: str, now: datetime) -> int:
    """Whole days from the time in *field* until *now*; 0 when it cannot be read."""
    try:
        then = datetime.fromisoformat(str(m[field]))
        if then.tzinfo is None:
            then = then.replace(tzinfo=UTC)
        return (now - then).days
    except (KeyError, ValueError):
        return 0
