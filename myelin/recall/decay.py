"""Synaptic decay — access-based TTL pruning.

A memory is pruned when EITHER condition is met:
  - days since last access > max_idle_days AND access_count < min_access_count
  - days since last access > max_idle_days_absolute
    (hard cap, regardless of access count)

The absolute threshold prevents "immortal" memories that were accessed a
few times years ago from accumulating forever.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from ..config import settings


def find_stale(
    metadata_list: list[dict[str, Any]],
    *,
    max_idle_days: int | None = None,
    min_access_count: int | None = None,
    max_idle_days_absolute: int | None = None,
    exclude_ids: set[str] | None = None,
) -> list[str]:
    """Return IDs of memories that should be pruned.

    Entries whose IDs are in *exclude_ids* (pinned memories) never decay.
    """
    max_days = max_idle_days if max_idle_days is not None else settings.max_idle_days
    min_count = (
        min_access_count if min_access_count is not None else settings.min_access_count
    )
    abs_max = (
        max_idle_days_absolute
        if max_idle_days_absolute is not None
        else settings.max_idle_days_absolute
    )
    now = datetime.now(UTC)
    stale_ids: list[str] = []

    exclude = exclude_ids or set()
    for entry in metadata_list:
        if entry["id"] in exclude:
            continue
        raw_last = entry.get("last_accessed")
        if not raw_last:
            continue  # corrupted row — skip rather than crash
        try:
            last = datetime.fromisoformat(raw_last)
        except (ValueError, TypeError):
            continue
        idle_days = (now - last).days
        try:
            access_count = int(entry.get("access_count", 0))
        except (ValueError, TypeError):
            access_count = 0

        # Low-access memories decay at the normal threshold
        if idle_days > max_days and access_count < min_count:
            stale_ids.append(entry["id"])
        # Hard cap: even frequently accessed memories expire eventually
        elif idle_days > abs_max:
            stale_ids.append(entry["id"])

    return stale_ids


def find_lru(
    metadata_list: list[dict[str, Any]],
    n: int,
    *,
    exclude_ids: set[str] | None = None,
) -> list[str]:
    """Return the IDs of the *n* least-recently-used memories.

    Entries whose IDs are in *exclude_ids* (e.g. pinned memories) are
    skipped so they are never selected for eviction.
    """
    if n <= 0:
        return []
    exclude = exclude_ids or set()
    candidates = [
        m for m in metadata_list if m["id"] not in exclude and m.get("last_accessed")
    ]
    candidates.sort(key=lambda m: m["last_accessed"])
    return [m["id"] for m in candidates[:n]]
