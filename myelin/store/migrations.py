"""Data-directory schema migrations.

The memory collection records a ``schema_version`` in its ChromaDB metadata.
When a release changes how memories are stored, it adds a step here and bumps
``SCHEMA_VERSION``; ``migrate()`` runs the missing steps the first time the
new release opens an existing data directory.

Rules for a migration step:

- Idempotent — several server processes may open the same directory at once,
  and a step can be interrupted and re-run.
- Additive where possible, so the previous release can still read the data.
- Described in the README "Upgrading" section and the release notes.
- Merged to ``main`` in its own small PR before the work that depends on it,
  so there is one linear schema history and branches build on top of it.

``tests/store/test_migrations.py`` fails when the stored layout changes
without a new version.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 3

_BATCH = 2000


def _mark_shared_namespace(collection: Any) -> int:
    """v2: memories stored without an ``agent_id`` get ``agent_id=""``.

    ChromaDB cannot filter on a missing key, so the shared namespace needs an
    explicit marker for recall to select "this agent's memories plus shared".
    """
    found = collection.get(include=["metadatas"])
    ids = [
        mid
        for mid, meta in zip(found["ids"], found["metadatas"] or [])
        if "agent_id" not in meta
    ]
    for i in range(0, len(ids), _BATCH):
        batch = ids[i : i + _BATCH]
        collection.update(ids=batch, metadatas=[{"agent_id": ""}] * len(batch))
    return len(ids)


def _date_untagged_memories(collection: Any) -> int:
    """v3: memories without a date tag get ``session_date`` from ``created_at``.

    ``session_date`` (a day ordinal) drives temporal queries and the recency
    gradient.  It used to be set only from a ``YYYY/MM/DD`` tag, so ordinary
    memories were invisible to "3 days ago"-style recall.
    """
    found = collection.get(include=["metadatas"])
    ids: list[str] = []
    metadatas: list[dict[str, int]] = []
    for mid, meta in zip(found["ids"], found["metadatas"] or []):
        if "session_date" in meta or "created_at" not in meta:
            continue
        created = datetime.fromisoformat(str(meta["created_at"]))
        if created.tzinfo is not None:
            created = created.astimezone(UTC)
        ids.append(mid)
        metadatas.append({"session_date": created.toordinal()})
    for i in range(0, len(ids), _BATCH):
        collection.update(ids=ids[i : i + _BATCH], metadatas=metadatas[i : i + _BATCH])
    return len(ids)


# Step that upgrades the data *to* the keyed version.
_STEPS: dict[int, Callable[[Any], int]] = {
    2: _mark_shared_namespace,
    3: _date_untagged_memories,
}


def stored_version(collection: Any) -> int:
    """Schema version recorded in *collection* (1 = before versioning)."""
    return int((collection.metadata or {}).get("schema_version", 1))


def migrate(collection: Any) -> None:
    """Bring *collection* up to ``SCHEMA_VERSION``; no-op when already there."""
    meta = dict(collection.metadata or {})
    version = stored_version(collection)
    if version == SCHEMA_VERSION:
        return
    if version > SCHEMA_VERSION:
        logger.warning(
            "Data directory has schema v%d but this code only knows v%d — it "
            "was written by a newer release or branch. Upgrade myelin-mcp (or "
            "rebase onto the migration); memories stored now may not be "
            "visible to the newer code.",
            version,
            SCHEMA_VERSION,
        )
        return
    if collection.count() > 0:
        for target in range(version + 1, SCHEMA_VERSION + 1):
            changed = _STEPS[target](collection)
            logger.info(
                "Migrated data to schema v%d (%d memories updated)", target, changed
            )
    # ChromaDB rejects modify() calls that restate the hnsw:* settings.
    meta = {k: v for k, v in meta.items() if not k.startswith("hnsw:")}
    collection.modify(metadata={**meta, "schema_version": SCHEMA_VERSION})
