"""Tests for data-directory schema migrations."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import chromadb
import pytest

from myelin.config import MyelinSettings
from myelin.models import MemoryMetadata
from myelin.store.hippocampus import Hippocampus
from myelin.store.migrations import _STEPS, SCHEMA_VERSION, migrate

# Metadata keys a fully-populated stored memory carries, per schema version.
# If test_stored_layout_matches_schema_version fails, the on-disk layout
# changed: add a step to myelin/store/migrations.py, bump SCHEMA_VERSION, add
# the new layout here and a row to the README "Data migrations" table — in
# its own PR, merged before the work that needs it.
_LAYOUTS: dict[int, set[str]] = {
    2: {
        "access_count",
        "agent_id",
        "created_at",
        "ec_region",
        "ec_speakers",
        "ec_topics",
        "language",
        "last_accessed",
        "memory_type",
        "parent_id",
        "project",
        "scope",
        "session_date",
        "source",
        "tags",
    },
}
# v3 added no key: it made session_date present on every memory.
_LAYOUTS[3] = _LAYOUTS[2]
# v4 added no key either: it changed which day session_date holds (local).
_LAYOUTS[4] = _LAYOUTS[3]


def test_stored_layout_matches_schema_version(hippocampus: Hippocampus) -> None:
    memory = hippocampus.store(
        "Alice: we moved the auth service to Postgres and deployed it "
        "with Docker on Friday",
        MemoryMetadata(
            project="web",
            language="python",
            scope="auth",
            memory_type="semantic",
            tags=["2026/11/20 (Fri) 10:00"],
            source="test",
            agent_id="bot",
        ),
    )
    assert memory is not None
    stored = hippocampus._chroma.memories.get(ids=[memory.id])["metadatas"][0]
    assert set(stored) == _LAYOUTS[SCHEMA_VERSION]
    assert hippocampus.schema_version == SCHEMA_VERSION


def test_every_version_has_a_step_and_is_documented() -> None:
    versions = list(range(2, SCHEMA_VERSION + 1))
    assert sorted(_STEPS) == versions
    assert sorted(_LAYOUTS) == versions
    readme = (Path(__file__).parents[2] / "README.md").read_text()
    for version in versions:
        assert f"\n| {version} | " in readme, f"README lacks schema v{version}"


def _legacy_collection() -> Any:
    """A collection as written before schema versions existed."""
    collection = chromadb.EphemeralClient().create_collection(
        f"legacy_{uuid4().hex[:12]}",
        metadata={"hnsw:space": "cosine", "embedding_model": "all-MiniLM-L6-v2"},
    )
    collection.add(
        ids=["shared", "owned"],
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
        metadatas=[{"project": "web"}, {"project": "web", "agent_id": "bot"}],
    )
    return collection


def _agent_ids(collection: Any) -> dict[str, Any]:
    found = collection.get(include=["metadatas"])
    return {i: m.get("agent_id") for i, m in zip(found["ids"], found["metadatas"])}


def test_migrate_marks_shared_memories_and_records_version() -> None:
    collection = _legacy_collection()

    migrate(collection)

    assert _agent_ids(collection) == {"shared": "", "owned": "bot"}
    assert collection.metadata["schema_version"] == SCHEMA_VERSION
    assert collection.metadata["embedding_model"] == "all-MiniLM-L6-v2"
    assert collection.get(ids=["shared"])["metadatas"][0]["project"] == "web"


def test_migrate_dates_untagged_memories_from_created_at(
    set_timezone: Callable[[str], None],
) -> None:
    set_timezone("UTC0")
    collection = chromadb.EphemeralClient().create_collection(
        f"v2_{uuid4().hex[:12]}",
        metadata={"hnsw:space": "cosine", "schema_version": 2},
    )
    collection.add(
        ids=["untagged", "tagged"],
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
        metadatas=[
            {"agent_id": "", "created_at": "2026-03-05T23:30:00+00:00"},
            {
                "agent_id": "",
                "created_at": "2026-03-05T23:30:00+00:00",
                "tags": "2023/05/20 (Sat) 02:21",
                "session_date": date(2023, 5, 20).toordinal(),
            },
        ],
    )

    migrate(collection)

    found = collection.get(include=["metadatas"])
    days = {i: m["session_date"] for i, m in zip(found["ids"], found["metadatas"])}
    assert days == {
        "untagged": date(2026, 3, 5).toordinal(),
        "tagged": date(2023, 5, 20).toordinal(),
    }
    assert collection.metadata["schema_version"] == SCHEMA_VERSION


def test_untagged_memory_is_dated_at_store_time(hippocampus: Hippocampus) -> None:
    memory = hippocampus.store("The staging cluster was resized to six nodes")
    assert memory is not None
    stored = hippocampus._chroma.memories.get(ids=[memory.id])["metadatas"][0]
    assert stored["session_date"] == datetime.now().toordinal()  # local day


def test_migrate_redates_untagged_memories_in_local_time(
    set_timezone: Callable[[str], None],
) -> None:
    """A v3 directory dated memories by UTC day; v4 uses the local day."""
    set_timezone("PST8")
    collection = chromadb.EphemeralClient().create_collection(
        f"v3_{uuid4().hex[:12]}",
        metadata={"hnsw:space": "cosine", "schema_version": 3},
    )
    stored = "2026-03-06T01:00:00+00:00"  # 17:00 on 5 March in UTC-8
    collection.add(
        ids=["evening", "morning", "tagged"],
        embeddings=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        metadatas=[
            {"created_at": stored, "session_date": date(2026, 3, 6).toordinal()},
            {
                "created_at": "2026-03-06T18:00:00+00:00",  # 10:00 on 6 March
                "session_date": date(2026, 3, 6).toordinal(),
            },
            {
                "created_at": stored,
                "tags": "work,2023/05/20 (Sat) 02:21",
                "session_date": date(2023, 5, 20).toordinal(),
            },
        ],
    )

    migrate(collection)
    migrate(collection)

    found = collection.get(include=["metadatas"])
    days = {i: m["session_date"] for i, m in zip(found["ids"], found["metadatas"])}
    assert days == {
        "evening": date(2026, 3, 5).toordinal(),
        "morning": date(2026, 3, 6).toordinal(),
        "tagged": date(2023, 5, 20).toordinal(),
    }
    assert collection.metadata["schema_version"] == SCHEMA_VERSION


def test_migrate_is_idempotent() -> None:
    collection = _legacy_collection()
    migrate(collection)
    migrate(collection)
    assert _agent_ids(collection) == {"shared": "", "owned": "bot"}


def test_migrate_leaves_newer_schema_untouched(
    caplog: pytest.LogCaptureFixture,
) -> None:
    collection = _legacy_collection()
    collection.modify(metadata={"schema_version": SCHEMA_VERSION + 1})

    with caplog.at_level(logging.WARNING):
        migrate(collection)

    assert "newer release" in caplog.text
    assert _agent_ids(collection) == {"shared": None, "owned": "bot"}
    assert collection.metadata["schema_version"] == SCHEMA_VERSION + 1


def test_existing_data_dir_is_migrated_on_open(tmp_settings: MyelinSettings) -> None:
    """Memories written by an older release stay recallable after upgrading."""
    old = Hippocampus(cfg=tmp_settings)
    memory = old.store("The deploy pipeline promotes builds with ArgoCD")
    assert memory is not None
    # Rewind to the pre-versioning layout: no marker, no schema version.
    legacy_meta = old._chroma.memories.get(ids=[memory.id])["metadatas"][0]
    del legacy_meta["agent_id"]
    old._chroma.memories.delete(ids=[memory.id])
    old._chroma.memories.add(
        ids=[memory.id],
        embeddings=[old.embedder.encode(memory.content).tolist()],
        documents=[memory.content],
        metadatas=[legacy_meta],
    )
    old._chroma.memories.modify(metadata={"embedding_model": "all-MiniLM-L6-v2"})
    assert old.schema_version == 1

    upgraded = Hippocampus(cfg=tmp_settings, embedder=old.embedder)

    assert upgraded.schema_version == SCHEMA_VERSION
    assert upgraded.get_all_metadata()[0]["agent_id"] == ""
    assert [r.memory.id for r in upgraded.recall("deploy pipeline")] == [memory.id]
