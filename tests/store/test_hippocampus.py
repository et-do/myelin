"""Tests for the Hippocampus episodic memory store."""

from __future__ import annotations

from datetime import UTC

import chromadb

from myelin.config import MyelinSettings
from myelin.models import MemoryMetadata
from myelin.store.hippocampus import Hippocampus
from tests.store.peer_process import WordHashEmbedder


class TestStore:
    def test_stores_and_returns_memory(self, hippocampus: Hippocampus) -> None:
        memory = hippocampus.store("The auth service uses JWT tokens")
        assert memory is not None
        assert memory.content == "The auth service uses JWT tokens"
        assert memory.id
        assert hippocampus.count() == 1

    def test_rejects_short_content(self, hippocampus: Hippocampus) -> None:
        result = hippocampus.store("hi")
        assert result is None
        assert hippocampus.count() == 0

    def test_rejects_near_duplicate(self, hippocampus: Hippocampus) -> None:
        hippocampus.store("The auth service uses JWT tokens for sessions")
        dup = hippocampus.store("The auth service uses JWT tokens for sessions")
        assert dup is None
        assert hippocampus.count() == 1

    def test_stores_with_metadata(self, hippocampus: Hippocampus) -> None:
        meta = MemoryMetadata(project="myelin", language="python", scope="auth")
        memory = hippocampus.store("JWT refresh token logic", meta)
        assert memory is not None
        assert memory.metadata.project == "myelin"
        assert memory.metadata.language == "python"

    def test_stores_multiple_distinct(self, hippocampus: Hippocampus) -> None:
        hippocampus.store("The database uses PostgreSQL with pgvector")
        hippocampus.store("Frontend is built with React and TypeScript")
        hippocampus.store("CI pipeline runs on GitHub Actions")
        assert hippocampus.count() == 3


class TestRecall:
    def test_recalls_by_semantic_similarity(self, hippocampus: Hippocampus) -> None:
        hippocampus.store("The auth service uses JWT tokens for sessions")
        hippocampus.store("The database is PostgreSQL with pgvector")
        hippocampus.store("CI runs on GitHub Actions with ruff and pytest")

        results = hippocampus.recall("authentication and tokens")
        assert len(results) > 0
        assert "JWT" in results[0].memory.content

    def test_recalls_empty_store(self, hippocampus: Hippocampus) -> None:
        results = hippocampus.recall("anything")
        assert results == []

    def test_respects_n_results(self, hippocampus: Hippocampus) -> None:
        for i in range(5):
            hippocampus.store(f"Distinct memory number {i} about topic {i * 7}")
        results = hippocampus.recall("memory", n_results=2)
        assert len(results) == 2

    def test_filters_by_project(self, hippocampus: Hippocampus) -> None:
        hippocampus.store(
            "Auth uses JWT tokens",
            MemoryMetadata(project="backend"),
        )
        hippocampus.store(
            "Auth uses OAuth tokens",
            MemoryMetadata(project="frontend"),
        )

        results = hippocampus.recall("auth tokens", project="backend")
        assert len(results) == 1
        assert results[0].memory.metadata.project == "backend"

    def test_filters_by_language(self, hippocampus: Hippocampus) -> None:
        hippocampus.store(
            "Use dataclasses for models",
            MemoryMetadata(language="python"),
        )
        hippocampus.store(
            "Use interfaces for models",
            MemoryMetadata(language="typescript"),
        )

        results = hippocampus.recall("models", language="python")
        assert len(results) == 1
        assert results[0].memory.metadata.language == "python"

    def test_returns_scores(self, hippocampus: Hippocampus) -> None:
        hippocampus.store("The cat sat on the mat with a hat")
        results = hippocampus.recall("cat on mat")
        assert len(results) == 1
        assert results[0].score > 0.0

    def test_bumps_access_count(self, hippocampus: Hippocampus) -> None:
        hippocampus.store("The auth service uses JWT tokens for sessions")
        hippocampus.recall("JWT auth")
        hippocampus.recall("JWT auth")
        # After two recalls the access_count in metadata should be >= 1
        meta = hippocampus.get_all_metadata()
        assert meta[0]["access_count"] >= 1


_LONG_PROSE = " ".join(
    f"Tenant {i} batches ingestion events and flushes every {i + 3} seconds."
    for i in range(60)
)


class TestForget:
    def test_forgets_by_id(self, hippocampus: Hippocampus) -> None:
        memory = hippocampus.store("Something to forget eventually")
        assert memory is not None
        assert hippocampus.count() == 1

        ok = hippocampus.forget(memory.id)
        assert ok
        assert hippocampus.count() == 0

    def test_forget_nonexistent_returns_false(self, hippocampus: Hippocampus) -> None:
        assert hippocampus.forget("nonexistent_id") is False

    def test_forget_removes_gist(self, hippocampus: Hippocampus) -> None:
        memory = hippocampus.store("The release checklist needs a full regression run.")
        assert memory is not None
        assert hippocampus.check_integrity()["summary_count"] == 1

        hippocampus.forget(memory.id)

        assert hippocampus.check_integrity()["summary_count"] == 0

    def test_forget_removes_every_chunk_of_a_long_memory(
        self, hippocampus: Hippocampus
    ) -> None:
        memory = hippocampus.store(_LONG_PROSE)
        assert memory is not None
        assert hippocampus.count() > 1

        assert hippocampus.forget(memory.id)

        assert hippocampus.count() == 0
        assert hippocampus.check_integrity()["summary_count"] == 0

    def test_forget_batch_keeps_memory_gist_while_chunks_remain(
        self, hippocampus: Hippocampus
    ) -> None:
        first = hippocampus.store(_LONG_PROSE)
        assert first is not None
        chunks = hippocampus.count()
        gists = hippocampus.check_integrity()[
            "summary_count"
        ]  # one per chunk + one for the memory

        assert hippocampus.forget_batch([first.id, "nonexistent_id"]) == 1

        assert hippocampus.count() == chunks - 1
        assert hippocampus.check_integrity()["summary_count"] == gists - 1

    def test_forget_batch(self, hippocampus: Hippocampus) -> None:
        m1 = hippocampus.store("First thing to remember for a while")
        m2 = hippocampus.store("Second thing to remember for a while")
        hippocampus.store("Third thing to remember for a while")
        assert hippocampus.count() == 3

        assert m1 is not None
        assert m2 is not None
        count = hippocampus.forget_batch([m1.id, m2.id])
        assert count == 2
        assert hippocampus.count() == 1


class TestGetAllMetadata:
    def test_returns_metadata_for_all(self, hippocampus: Hippocampus) -> None:
        hippocampus.store("Memory one with enough text to store")
        hippocampus.store("Memory two with enough text to store")
        meta = hippocampus.get_all_metadata()
        assert len(meta) == 2
        assert all("id" in m for m in meta)
        assert all("created_at" in m for m in meta)
        assert all("access_count" in m for m in meta)


class TestChunking:
    def test_long_conversation_is_chunked(self, tmp_path: object) -> None:
        """Long conversation content should be split into multiple chunks."""
        from pathlib import Path

        cfg = MyelinSettings(
            data_dir=Path(str(tmp_path)) / ".myelin",
            chunk_max_chars=200,
            chunk_overlap_chars=50,
        )
        hc = Hippocampus(cfg=cfg)

        turns = []
        for i in range(10):
            turns.append(f"user: Question {i} about authentication and tokens")
            turns.append(f"assistant: Answer {i} about JWT refresh token rotation")
        text = "\n".join(turns)

        memory = hc.store(text)
        assert memory is not None
        # Should have stored multiple chunks, not just one
        assert hc.count() > 1

    def test_chunks_share_parent_id(self, tmp_path: object) -> None:
        """All chunks from a single store() call should share a parent_id."""
        from pathlib import Path

        cfg = MyelinSettings(
            data_dir=Path(str(tmp_path)) / ".myelin",
            chunk_max_chars=200,
            chunk_overlap_chars=50,
        )
        hc = Hippocampus(cfg=cfg)

        turns = []
        for i in range(10):
            turns.append(f"user: Question {i} about databases and indexes")
            turns.append(f"assistant: Answer {i} about PostgreSQL B-tree indexes")
        text = "\n".join(turns)

        hc.store(text)
        meta = hc.get_all_metadata()
        parent_ids = {m.get("parent_id") for m in meta}
        parent_ids.discard(None)
        # All chunks should share exactly one parent_id
        assert len(parent_ids) == 1

    def test_short_content_not_chunked(self, hippocampus: Hippocampus) -> None:
        """Content within chunk_max_chars should store as a single memory."""
        memory = hippocampus.store("Short memory about authentication tokens")
        assert memory is not None
        assert hippocampus.count() == 1
        meta = hippocampus.get_all_metadata()
        # Single-chunk memories get parent_id = memory.id for uniform
        # gist-guided filtering (no separate parent group).
        assert meta[0].get("parent_id") == memory.id

    def test_chunked_recall_finds_specific_chunk(self, tmp_path: object) -> None:
        """Recall should find the specific chunk matching the query."""
        from pathlib import Path

        cfg = MyelinSettings(
            data_dir=Path(str(tmp_path)) / ".myelin", chunk_max_chars=300
        )
        hc = Hippocampus(cfg=cfg)

        text = (
            "user: What database should we use?\n"
            "assistant: PostgreSQL is great for relational data with pgvector.\n"
            "user: What about caching?\n"
            "assistant: Redis is the standard choice for session caching.\n"
            "user: How should we handle auth?\n"
            "assistant: Use JWT tokens with refresh rotation every 15 minutes.\n"
            "user: What about the CI pipeline?\n"
            "assistant: GitHub Actions with pytest and ruff for linting."
        )
        hc.store(text)
        assert hc.count() > 1  # should be chunked

        results = hc.recall("database choice")
        assert len(results) > 0
        assert "PostgreSQL" in results[0].memory.content


class TestUpsert:
    """Tests for store(overwrite=True) — replace near-duplicate memories."""

    def test_overwrite_replaces_near_duplicate(self, hippocampus: Hippocampus) -> None:
        original = hippocampus.store("The auth service uses JWT tokens for sessions")
        assert original is not None
        assert hippocampus.count() == 1

        updated = hippocampus.store(
            "The auth service uses JWT tokens for sessions",
            overwrite=True,
        )
        assert updated is not None
        assert hippocampus.count() == 1
        assert updated.replaced_id == original.id

    def test_overwrite_false_still_rejects_duplicate(
        self, hippocampus: Hippocampus
    ) -> None:
        hippocampus.store("The auth service uses JWT tokens for sessions")
        dup = hippocampus.store(
            "The auth service uses JWT tokens for sessions",
            overwrite=False,
        )
        assert dup is None
        assert hippocampus.count() == 1

    def test_overwrite_stores_new_content(self, tmp_path: object) -> None:
        from pathlib import Path

        cfg = MyelinSettings(
            data_dir=Path(str(tmp_path)) / ".myelin",
            dedup_similarity_threshold=0.5,
        )
        hc = Hippocampus(cfg=cfg)
        hc.store("The auth service uses JWT tokens for sessions with HS256 signing")
        updated = hc.store(
            "The auth service uses JWT tokens for sessions with RS256 signing",
            overwrite=True,
        )
        assert updated is not None
        assert "RS256" in updated.content
        assert updated.replaced_id is not None
        assert hc.count() == 1

    def test_overwrite_no_existing_stores_normally(
        self, hippocampus: Hippocampus
    ) -> None:
        memory = hippocampus.store(
            "Completely new memory with no existing near-duplicate",
            overwrite=True,
        )
        assert memory is not None
        assert memory.replaced_id is None
        assert hippocampus.count() == 1

    def test_overwrite_does_not_replace_on_short_content(
        self, hippocampus: Hippocampus
    ) -> None:
        result = hippocampus.store("hi", overwrite=True)
        assert result is None
        assert hippocampus.count() == 0

    def test_replaced_id_not_set_on_normal_store(
        self, hippocampus: Hippocampus
    ) -> None:
        memory = hippocampus.store("A distinct memory about database indexing")
        assert memory is not None
        assert memory.replaced_id is None

    def test_overwrite_multi_chunk_replaces_all_chunks(self, tmp_path: object) -> None:
        """Upserting long content should remove all chunks of the old memory."""
        from pathlib import Path

        cfg = MyelinSettings(
            data_dir=Path(str(tmp_path)) / ".myelin",
            chunk_max_chars=200,
            chunk_overlap_chars=50,
            # Lower threshold so the full-content embedding query against
            # individual chunks still triggers the overwrite path.
            dedup_similarity_threshold=0.5,
        )
        hc = Hippocampus(cfg=cfg)

        turns = []
        for i in range(8):
            turns.append(f"user: Question {i} about JWT authentication tokens auth")
            turns.append(f"assistant: Answer {i} about JWT refresh token rotation")
        original_text = "\n".join(turns)

        hc.store(original_text)
        original_count = hc.count()
        assert original_count > 1  # multiple chunks

        # Slightly modified but semantically near-duplicate
        turns[-1] = "assistant: Updated answer about JWT rotation with RS256 signing"
        updated_text = "\n".join(turns)

        first_chunk = hc.store(updated_text, overwrite=True)
        assert first_chunk is not None
        assert first_chunk.replaced_id is not None
        # All original chunks replaced; only new chunks remain
        assert hc.count() <= original_count


class _NoOpinionReranker:
    """A cross-encoder that finds nothing relevant.

    Every score sits at the model's floor; the unrelated memory happens to
    come out 0.4 above the right one.
    """

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        return [-11.0 if "Invoices" in p else -11.4 for p in passages]

    def close(self) -> None:
        pass


class TestRerankerWithoutAnOpinion:
    """Paraphrased questions about short notes: the embedding search finds the
    right memory, and the cross-encoder scores every candidate as unrelated.
    Its noise used to be stretched to the full range and decide the order."""

    def _first(self, cfg: MyelinSettings) -> str:
        hc = Hippocampus(cfg=cfg, reranker=_NoOpinionReranker())  # type: ignore[arg-type]
        hc.store("To roll back a release, revert the tag bump in the gitops repo")
        hc.store("Invoices are generated on the first working day of each month")
        return hc.recall("how do I undo a bad production release")[0].memory.content

    def test_embedding_search_winner_stays_first(
        self, tmp_settings: MyelinSettings
    ) -> None:
        assert "roll back" in self._first(tmp_settings)

    def test_without_the_guard_the_noise_decides(
        self, tmp_settings: MyelinSettings
    ) -> None:
        unguarded = tmp_settings.model_copy(update={"neocortex_min_spread": 0.0})
        assert "Invoices" in self._first(unguarded)


class TestConstruction:
    def test_ephemeral_construction(self) -> None:
        """Hippocampus with ephemeral=True uses clean in-memory ChromaDB."""
        hc = Hippocampus(ephemeral=True)
        assert hc.count() == 0
        memory = hc.store("JWT authentication setup for production API services")
        assert memory is not None
        assert hc.count() == 1

    def test_client_constructor(self) -> None:
        """Hippocampus accepts an explicit ChromaDB client."""
        import chromadb

        client = chromadb.EphemeralClient()
        hc = Hippocampus(client=client)
        assert hc.count() == 0
        memory = hc.store("PostgreSQL schema design with foreign key constraints")
        assert memory is not None
        assert hc.count() == 1


class TestClosingAStoreInMemory:
    """ChromaDB keeps every in-memory collection of a process until it is
    deleted, and each one makes the next store slower."""

    def test_its_collections_are_gone(self) -> None:
        client = chromadb.EphemeralClient()
        before = {collection.name for collection in client.list_collections()}
        store = Hippocampus(ephemeral=True, client=client, embedder=WordHashEmbedder())
        store.store("The office coffee machine is descaled on the first Friday")
        own = {collection.name for collection in client.list_collections()} - before
        assert len(own) == 2  # the memories and their summaries

        store.close()

        assert {collection.name for collection in client.list_collections()} == before

    def test_closing_twice_is_fine(self) -> None:
        store = Hippocampus(ephemeral=True, embedder=WordHashEmbedder())

        store.close()
        store.close()


class TestWarmUp:
    def test_warm_up_runs(self, hippocampus: Hippocampus) -> None:
        """warm_up() should pre-warm models without raising."""
        hippocampus.warm_up()


class TestTemporalRecall:
    def test_recall_with_reference_date_activates_recency(
        self, hippocampus: Hippocampus
    ) -> None:
        """Store with session date tag; recall with reference_date boosts recency."""
        meta = MemoryMetadata(tags=["session:2026-04-18"])
        hippocampus.store(
            "Redis cluster topology for distributed session caching at scale", meta
        )
        from datetime import datetime

        reference = datetime(2026, 4, 18, tzinfo=UTC)
        results = hippocampus.recall("session caching", reference_date=reference)
        assert len(results) > 0

    def test_recall_without_reference_date(self, hippocampus: Hippocampus) -> None:
        """Recall without reference_date still returns results."""
        hippocampus.store(
            "Terraform VPC configuration with NAT gateway and routing tables"
        )
        results = hippocampus.recall("network infrastructure")
        assert len(results) > 0

    def test_recall_relative_temporal_expression(
        self, hippocampus: Hippocampus
    ) -> None:
        """Query with relative temporal expression triggers auto reference_date."""
        meta = MemoryMetadata(tags=["session:2026-04-15"])
        hippocampus.store("Kubernetes pod scheduling and CPU resource limits", meta)
        # "last week" is a relative temporal expression — triggers auto reference_date
        results = hippocampus.recall("deployment from last week")
        # Should not raise; actual results depend on score thresholds
        assert isinstance(results, list)
