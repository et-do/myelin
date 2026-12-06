"""Tests for MemoryEngine: what store, recall, forget, pin and upkeep do."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from myelin.config import MyelinSettings
from myelin.engine import MemoryEngine
from myelin.errors import DamagedIndexError
from tests.store.damaged_directory import damage, memory


class TestDoStore:
    def test_stores_valid_content(self, engine: MemoryEngine) -> None:
        result = engine.store("The auth service uses JWT tokens")
        assert result["status"] == "stored"
        assert result["id"] is not None
        assert result["reason"] is None

    def test_rejects_short_content(self, engine: MemoryEngine) -> None:
        result = engine.store("hi")
        assert result["status"] == "rejected"
        assert result["id"] is None
        assert result["reason"] is not None

    def test_rejects_oversized_content(self, engine: MemoryEngine) -> None:
        result = engine.store("x" * 500_001)
        assert result["status"] == "rejected"
        assert result["id"] is None
        assert "limit" in result["reason"]

    def test_response_always_has_stable_keys(self, engine: MemoryEngine) -> None:
        """Every store response has id, status, and reason regardless of outcome."""
        for content in ["hi", "The auth service uses JWT tokens for sessions"]:
            r = engine.store(content)
            assert "id" in r
            assert "status" in r
            assert "reason" in r

    def test_stores_with_metadata(self, engine: MemoryEngine) -> None:
        result = engine.store(
            "Uses PostgreSQL for persistence",
            project="backend",
            language="python",
            scope="database",
            tags="db,postgres",
            source="copilot",
        )
        assert result["status"] == "stored"

    def test_new_memory_access_count_is_one(self) -> None:
        """Stored memories start with access_count=1 (the store itself counts)."""
        from myelin.models import Memory

        m = Memory(content="test")
        assert m.access_count == 1

    def test_relations_writes_edges_to_neocortex(self, engine: MemoryEngine) -> None:
        """Explicit relations are stored as neocortex edges immediately."""
        result = engine.store(
            "AuthService depends on JWTHelper for token validation",
            relations='[["AuthService", "depends_on", "JWTHelper"]]',
        )
        assert result["status"] == "stored"
        assert result.get("relationships") == 1
        net = engine.neocortex
        rels = net.get_relationships("AuthService", predicate="depends_on")
        objects = [r["object"] for r in rels]
        assert "jwthelper" in objects

    def test_relations_multiple_triples(self, engine: MemoryEngine) -> None:
        """Multiple triples are all written."""
        result = engine.store(
            "The API gateway routes to AuthService and PaymentService",
            relations=(
                '[["APIGateway","routes_to","AuthService"],'
                '["APIGateway","routes_to","PaymentService"]]'
            ),
        )
        assert result["status"] == "stored"
        assert result.get("relationships") == 2

    def test_relations_invalid_json_is_ignored(self, engine: MemoryEngine) -> None:
        """Malformed JSON in relations never blocks the store."""
        result = engine.store(
            "The cache layer wraps Redis for session storage",
            relations="not valid json at all",
        )
        assert result["status"] == "stored"
        assert result.get("relationships") is None

    def test_relations_not_a_list_is_ignored(self, engine: MemoryEngine) -> None:
        result = engine.store(
            "The cache layer uses Redis for session data persistence",
            relations='{"subject": "A", "predicate": "rel", "object": "B"}',
        )
        assert result["status"] == "stored"
        assert result.get("relationships") is None

    def test_relations_malformed_triple_skipped(self, engine: MemoryEngine) -> None:
        """Triples with wrong length or non-string values are silently skipped."""
        result = engine.store(
            "Scheduler dispatches tasks using Celery for async processing",
            relations='[["OnlyTwo", "items"], ["ValidA", "uses", "ValidB"], [1, 2, 3]]',
        )
        assert result["status"] == "stored"
        # Only the valid triple ("ValidA","uses","ValidB") should be counted
        assert result.get("relationships") == 1

    def test_relations_empty_string_field_skipped(self, engine: MemoryEngine) -> None:
        """Triples containing empty strings are silently skipped."""
        result = engine.store(
            "Worker processes jobs from the task queue using async handlers",
            relations='[["", "uses", "Redis"], ["Worker", "uses", ""]]',
        )
        assert result["status"] == "stored"
        assert result.get("relationships") is None

    def test_relations_on_rejected_store_not_written(
        self, engine: MemoryEngine
    ) -> None:
        """Relations must not be written if the store itself is rejected."""
        engine.store("hi", relations='[["A", "rel", "B"]]')
        net = engine.neocortex
        rels = net.get_relationships("A")
        assert rels == []

    def test_store_without_relations_has_no_relationships_key(
        self, engine: MemoryEngine
    ) -> None:
        result = engine.store(
            "The search service indexes documents using Elasticsearch"
        )
        assert "relationships" not in result


class TestDoRecall:
    def test_recalls_stored_memory(self, engine: MemoryEngine) -> None:
        engine.store("The auth service uses JWT tokens for sessions")
        results = engine.recall("authentication")
        assert len(results) >= 1
        assert "JWT" in results[0]["content"]

    def test_recalls_empty_returns_empty(self, engine: MemoryEngine) -> None:
        results = engine.recall("anything at all")
        assert results == []

    def test_oversized_query_returns_empty(self, engine: MemoryEngine) -> None:
        results = engine.recall("x" * 10_001)
        assert results == []

    def test_recall_includes_score(self, engine: MemoryEngine) -> None:
        engine.store("The CI pipeline uses GitHub Actions with pytest")
        results = engine.recall("continuous integration")
        assert len(results) >= 1
        assert "score" in results[0]
        assert results[0]["score"] > 0

    def test_recall_filters_by_project(self, engine: MemoryEngine) -> None:
        engine.store("Auth uses JWT tokens for sessions", project="api")
        engine.store("Auth uses OAuth tokens for sessions", project="web")
        results = engine.recall("authentication", project="api")
        assert len(results) == 1
        assert results[0]["project"] == "api"


class TestDoForget:
    def test_forgets_stored_memory(self, engine: MemoryEngine) -> None:
        store_result = engine.store("Something to forget eventually here")
        forget_result = engine.forget(store_result["id"])
        assert forget_result["status"] == "forgotten"

        # Verify it's gone
        status = engine.status()
        assert status["memory_count"] == 0

    def test_forget_unknown_id_reports_not_found(self, engine: MemoryEngine) -> None:
        assert engine.forget("does-not-exist")["status"] == "not_found"


class TestDoPin:
    def test_pin_returns_correct_shape(self, engine: MemoryEngine) -> None:
        s = engine.store("The system identity is 'myelin-agent' running on prod")
        result = engine.pin(s["id"], priority=0, label="identity")
        assert result["memory_id"] == s["id"]
        assert result["status"] == "pinned"
        assert result["priority"] == 0

    def test_unpin_returns_unpinned(self, engine: MemoryEngine) -> None:
        s = engine.store("Critical fact: we use JWT RS256 for auth across all services")
        engine.pin(s["id"])
        result = engine.unpin(s["id"])
        assert result["memory_id"] == s["id"]
        assert result["status"] == "unpinned"

    def test_unpin_missing_returns_not_found(self, engine: MemoryEngine) -> None:
        result = engine.unpin("nonexistent-id-xyz")
        assert result["status"] == "not_found"

    def test_pinned_count_reflected_in_status(self, engine: MemoryEngine) -> None:
        assert engine.status()["pinned_count"] == 0
        s = engine.store("Active project: Myelin graph UI on feat/graph-ui branch")
        engine.pin(s["id"])
        assert engine.status()["pinned_count"] == 1

    def test_pinned_memory_always_appears_in_recall(self, engine: MemoryEngine) -> None:
        """A pinned memory must appear in recall results even for unrelated queries."""
        pinned = engine.store("System identity: this agent is called 'myelin-prod'")
        engine.pin(pinned["id"], priority=0, label="identity")

        # Store an unrelated memory and recall on an unrelated topic
        engine.store("The database uses PostgreSQL for persistent storage")
        results = engine.recall("PostgreSQL database storage")

        result_ids = [r["id"] for r in results]
        assert pinned["id"] in result_ids, "Pinned memory must always appear in results"

    def test_pinned_memory_marked_in_results(self, engine: MemoryEngine) -> None:
        """Results from thalamic injection are marked with pinned=True."""
        pinned = engine.store("System identity: agent name is 'myelin-prod'")
        engine.pin(pinned["id"], priority=0)

        engine.store("Redis is used for session caching in the API layer")
        results = engine.recall("Redis session caching")

        # Find the pinned result in the response
        pinned_results = [r for r in results if r.get("pinned") is True]
        normal_results = [r for r in results if not r.get("pinned")]
        assert any(r["id"] == pinned["id"] for r in pinned_results)
        assert all(r["id"] != pinned["id"] for r in normal_results)

    def test_forget_also_unpins(self, engine: MemoryEngine) -> None:
        """Forgetting a pinned memory removes the pin too."""
        s = engine.store("Critical fact about production config for pinning test")
        engine.pin(s["id"])
        assert engine.status()["pinned_count"] == 1

        engine.forget(s["id"])
        assert engine.status()["pinned_count"] == 0

    def test_pinned_not_duplicated_when_already_recalled(
        self, engine: MemoryEngine
    ) -> None:
        """A pinned memory already in top-N results must not appear twice."""
        s = engine.store("JWT RS256 tokens are used for all API authentication")
        engine.pin(s["id"])

        results = engine.recall("JWT authentication tokens")
        ids = [r["id"] for r in results]
        assert ids.count(s["id"]) == 1, "Pinned memory should appear exactly once"


class TestDoDecaySweep:
    def test_sweep_on_empty_store(self, engine: MemoryEngine) -> None:
        result = engine.decay_sweep()
        assert result["pruned"] == 0
        assert result["remaining"] == 0

    def test_sweep_keeps_recent_memories(self, engine: MemoryEngine) -> None:
        engine.store("Fresh memory that was just stored today")
        result = engine.decay_sweep()
        assert result["pruned"] == 0
        assert result["remaining"] == 1


class TestDoStatus:
    def test_returns_status_fields(self, engine: MemoryEngine) -> None:
        result = engine.status()
        assert "memory_count" in result
        assert "entity_count" in result
        assert "relationship_count" in result
        assert "data_dir" in result
        assert "embedding_model" in result
        assert result["memory_count"] == 0


class TestDoConsolidate:
    def test_consolidate_empty(self, engine: MemoryEngine) -> None:
        result = engine.consolidate()
        assert result["memories_replayed"] == 0
        assert result["entities_found"] == 0
        assert result["relationships_created"] == 0

    def test_consolidate_extracts_entities(self, engine: MemoryEngine) -> None:
        engine.store("Kai Tanaka reviewed the OAuth migration for Project Alpha")
        engine.store("Project Alpha uses JWT tokens designed by Kai Tanaka")
        result = engine.consolidate()
        assert result["memories_replayed"] >= 1
        assert result["entities_found"] >= 1

    def test_consolidating_repeatedly_changes_nothing(
        self, engine: MemoryEngine
    ) -> None:
        """Auto-consolidation replays everything every N stores."""
        engine.store("Kai Tanaka reviewed the OAuth migration for Project Alpha")
        engine.store("Project Alpha uses JWT tokens designed by Kai Tanaka")
        first = engine.consolidate()
        net = engine.neocortex
        edges = net.db.execute("SELECT * FROM relationships ORDER BY 1, 3").fetchall()

        for _ in range(3):
            assert engine.consolidate() == first

        again = net.db.execute("SELECT * FROM relationships ORDER BY 1, 3").fetchall()
        assert again == edges
        assert max(row[3] for row in edges) == 2.0

    def test_forgotten_memory_leaves_the_graph_on_consolidation(
        self, engine: MemoryEngine
    ) -> None:
        engine.store("Kai Tanaka reviewed the OAuth migration for Project Alpha")
        gone = engine.store("Maria Lopez maintains the ChromaDB cluster for search")
        engine.consolidate()
        assert engine.neocortex.get_entity("maria lopez") is not None

        engine.forget(gone["id"])
        engine.consolidate()

        assert engine.neocortex.get_entity("maria lopez") is None
        assert engine.neocortex.get_entity("kai tanaka") is not None


class TestEndToEnd:
    def test_store_recall_forget_cycle(self, engine: MemoryEngine) -> None:
        # Store
        s1 = engine.store("PostgreSQL is the primary database")
        s2 = engine.store("Redis is used for caching sessions")
        assert s1["status"] == "stored"
        assert s2["status"] == "stored"

        # Recall
        results = engine.recall("database")
        assert len(results) >= 1
        contents = [r["content"] for r in results]
        assert any("PostgreSQL" in c for c in contents)

        # Forget one
        engine.forget(s1["id"])
        assert engine.status()["memory_count"] == 1

        # Remaining recall should find Redis, not PostgreSQL
        results = engine.recall("caching")
        assert len(results) == 1
        assert "Redis" in results[0]["content"]


class TestAutoConsolidation:
    def test_triggers_after_interval(self, tmp_settings: MyelinSettings) -> None:
        """Every Nth store replays all memories into the entity graph."""
        engine = MemoryEngine(
            tmp_settings.model_copy(update={"consolidation_interval": 3})
        )

        # Store 2 — no consolidation yet
        r1 = engine.store("Kai Tanaka works on Project Alpha backend")
        assert "consolidation" not in r1
        r2 = engine.store("Project Alpha uses JWT tokens for authentication")
        assert "consolidation" not in r2

        # Store 3 — triggers consolidation
        r3 = engine.store("Kai Tanaka deployed the OAuth service for Project Alpha")
        assert "consolidation" in r3
        assert r3["consolidation"]["memories_replayed"] >= 1

    def test_disabled_when_interval_zero(self, tmp_settings: MyelinSettings) -> None:
        """Setting consolidation_interval=0 disables auto-consolidation."""
        engine = MemoryEngine(
            tmp_settings.model_copy(update={"consolidation_interval": 0})
        )

        for i in range(5):
            result = engine.store(f"Memory number {i} about some topic here")
            assert "consolidation" not in result


class TestDoPinUnpin:
    def test_pin_returns_pinned_status(self, engine: MemoryEngine) -> None:
        result = engine.pin("mem-123", priority=2, label="important")
        assert result["status"] == "pinned"
        assert result["memory_id"] == "mem-123"
        assert result["priority"] == 2

    def test_unpin_existing_memory(self, engine: MemoryEngine) -> None:
        engine.pin("mem-456")
        result = engine.unpin("mem-456")
        assert result["status"] == "unpinned"

    def test_unpin_nonexistent_returns_not_found(self, engine: MemoryEngine) -> None:
        result = engine.unpin("does-not-exist")
        assert result["status"] == "not_found"

    def test_pinned_memories_injected_into_recall(self, engine: MemoryEngine) -> None:
        r = engine.store("The load balancer uses nginx with round-robin policy")
        memory_id = r["id"]
        engine.pin(memory_id, priority=1)

        # Recall with unrelated query — pinned memory should still appear
        results = engine.recall("completely unrelated query about cooking recipes")
        ids = [res["id"] for res in results]
        assert memory_id in ids


class TestDoDecaySweepWithStale:
    def test_sweep_prunes_stale_memories(
        self, engine: MemoryEngine, tmp_path: pytest.TempPathFactory
    ) -> None:
        """Memories with ancient last_accessed dates are pruned."""
        from unittest.mock import patch

        engine.store("Ancient ephemeral fact that should be pruned by decay")
        memory_id = engine.recall("ephemeral fact")[0]["id"]

        # Make find_stale return it as stale
        with patch("myelin.engine.find_stale", return_value=[memory_id]):
            result = engine.decay_sweep()

        assert result["pruned"] == 1
        assert result["remaining"] == 0


class TestDoStoreChunksAndReplace:
    def test_store_long_content_reports_chunks(self, engine: MemoryEngine) -> None:
        """Multi-chunk content returns chunks count in result."""
        # Use paragraph-split content so chunk_text generates multiple segments
        para1 = "The authentication service processes login requests. " * 10
        para2 = "JWT tokens are validated using RS256 asymmetric keys. " * 10
        long_content = para1 + "\n\n" + para2
        result = engine.store(long_content)
        assert result["status"] == "stored"
        assert "chunks" in result
        assert result["chunks"] > 1

    def test_store_overwrite_returns_replaced(self, engine: MemoryEngine) -> None:
        """store with overwrite=True on near-duplicate returns replaced key."""
        original = "The payment service uses Stripe for card processing"
        updated = "The payment service uses Stripe for all payment processing"
        engine.store(original)
        result = engine.store(updated, overwrite=True)
        assert result["status"] in ("updated", "stored")
        if result["status"] == "updated":
            assert "replaced" in result


class TestCredentialsAreNotStored:
    """Agents paste what they see; a token must not end up in memory."""

    # Assembled here so the file holds nothing that looks like a live token.
    TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    NOTE = f"The release bot pushes tags with {TOKEN} from the CI runner"

    def _stored_text(self, engine: MemoryEngine) -> str:
        return " ".join(m["content"] for m in engine.memories())

    def test_credential_is_blanked_out_before_storing(
        self, engine: MemoryEngine
    ) -> None:
        result = engine.store(self.NOTE)

        assert result["status"] == "stored"
        assert result["redacted"] == ["github-token"]
        assert self.TOKEN not in self._stored_text(engine)
        recalled = engine.recall("how does the release bot push tags")
        assert "[REDACTED:github-token]" in recalled[0]["content"]
        assert self.TOKEN not in json.dumps(recalled)

    def test_response_never_repeats_the_credential(self, engine: MemoryEngine) -> None:
        assert self.TOKEN not in json.dumps(engine.store(self.NOTE))

    def test_ordinary_memory_reports_nothing_redacted(
        self, engine: MemoryEngine
    ) -> None:
        result = engine.store("The release bot pushes tags from the CI runner")
        assert "redacted" not in result

    def test_credential_inside_a_long_document_is_removed_from_every_chunk(
        self, engine: MemoryEngine
    ) -> None:
        paragraph = "The deployment runbook describes each step of a release. " * 12
        document = paragraph + "\n\n" + self.NOTE + "\n\n" + paragraph
        result = engine.store(document)

        assert result["chunks"] > 1
        assert result["redacted"] == ["github-token"]
        assert self.TOKEN not in self._stored_text(engine)

    def test_ingested_files_are_scanned_too(
        self, engine: MemoryEngine, tmp_path: Path
    ) -> None:
        note = tmp_path / "notes.md"
        note.write_text(self.NOTE)
        engine.ingest(str(note))
        assert self.TOKEN not in self._stored_text(engine)
        assert "[REDACTED:github-token]" in self._stored_text(engine)

    def _store_unscanned(self, settings: MyelinSettings) -> None:
        """Write the note the way a version without the check did."""
        old = MemoryEngine(settings.model_copy(update={"secret_scan": "off"}))
        old.store(self.NOTE)
        old.close()

    def test_credential_stored_by_an_older_version_is_not_recalled(
        self, engine: MemoryEngine, tmp_settings: MyelinSettings
    ) -> None:
        self._store_unscanned(tmp_settings)
        assert self.TOKEN in self._stored_text(engine)  # it is on disk

        recalled = engine.recall("how does the release bot push tags")

        assert "[REDACTED:github-token]" in recalled[0]["content"]
        assert self.TOKEN not in json.dumps(recalled)

    def test_debug_recall_does_not_show_it_either(
        self, engine: MemoryEngine, tmp_settings: MyelinSettings
    ) -> None:
        self._store_unscanned(tmp_settings)
        report = engine.debug_recall("how does the release bot push tags")
        assert self.TOKEN not in json.dumps(report)

    def test_recall_returns_stored_text_as_it_is_when_the_check_is_off(
        self, tmp_settings: MyelinSettings
    ) -> None:
        self._store_unscanned(tmp_settings)
        engine = MemoryEngine(tmp_settings.model_copy(update={"secret_scan": "off"}))
        recalled = engine.recall("how does the release bot push tags")
        assert self.TOKEN in recalled[0]["content"]

    def test_reject_mode_stores_nothing_and_says_why(
        self, tmp_settings: MyelinSettings
    ) -> None:
        engine = MemoryEngine(tmp_settings.model_copy(update={"secret_scan": "reject"}))
        result = engine.store(self.NOTE)

        assert result["status"] == "rejected"
        assert result["reason"] == "contains a credential (github-token)"
        assert engine.status()["memory_count"] == 0

    def test_off_mode_stores_the_text_as_given(
        self, tmp_settings: MyelinSettings
    ) -> None:
        engine = MemoryEngine(tmp_settings.model_copy(update={"secret_scan": "off"}))
        result = engine.store(self.NOTE)

        assert "redacted" not in result
        assert self.TOKEN in self._stored_text(engine)


class TestScanStoredCredentials:
    """Data directories written before the store checked for credentials."""

    TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    NOTE = f"The release bot pushes tags with {TOKEN} from the CI runner"

    @pytest.fixture()
    def old_data(self, tmp_settings: MyelinSettings) -> dict[str, str]:
        """A directory holding one clean memory and one with a token."""
        old = MemoryEngine(tmp_settings.model_copy(update={"secret_scan": "off"}))
        clean = old.store("Deploys go out on Tuesdays after the release review")
        leaky = old.store(self.NOTE, project="infra")
        old.pin(leaky["id"])
        old.close()
        return {"clean": clean["id"], "leaky": leaky["id"]}

    def _everything_on_disk(self, engine: MemoryEngine) -> str:
        hc = engine.hippocampus
        memories = hc._collection.get(include=["documents", "metadatas"])
        summaries = hc._summaries._collection.get(include=["documents"])
        return json.dumps([memories["documents"], memories["metadatas"], summaries])

    def test_scan_lists_what_is_affected_without_the_credential(
        self, engine: MemoryEngine, old_data: dict[str, str]
    ) -> None:
        report = engine.scan_credentials()

        assert report["scanned"] == 2
        assert report["fixed"] is False
        memory_hits = [f for f in report["found"] if f["where"] == "memory"]
        assert memory_hits == [
            {
                "id": old_data["leaky"],
                "where": "memory",
                "project": "infra",
                "kinds": ["github-token"],
            }
        ]
        assert self.TOKEN not in json.dumps(report)
        assert self.TOKEN in self._everything_on_disk(engine)  # nothing changed

    def test_fix_removes_the_credential_from_everything_stored(
        self, engine: MemoryEngine, old_data: dict[str, str]
    ) -> None:
        report = engine.scan_credentials(fix=True)

        assert report["fixed"] is True
        on_disk = self._everything_on_disk(engine)
        assert self.TOKEN not in on_disk
        assert self.TOKEN.lower() not in on_disk.lower()  # nor as a topic keyword
        assert "[REDACTED:github-token]" in on_disk
        assert engine.scan_credentials()["found"] == []

    def test_fixed_memory_keeps_its_identity(
        self, engine: MemoryEngine, old_data: dict[str, str]
    ) -> None:
        before = {m["id"]: m for m in engine.memories()}
        engine.scan_credentials(fix=True)
        after = {m["id"]: m for m in engine.memories()}

        assert set(after) == set(before)
        leaky = after[old_data["leaky"]]
        for key in ("created_at", "access_count", "project", "parent_id"):
            assert leaky[key] == before[old_data["leaky"]][key]
        assert engine.status()["pinned_count"] == 1
        # The untouched memory is exactly as it was.
        assert after[old_data["clean"]] == before[old_data["clean"]]

    def test_fixed_memory_is_still_found_by_its_meaning(
        self, engine: MemoryEngine, old_data: dict[str, str]
    ) -> None:
        engine.scan_credentials(fix=True)
        recalled = engine.recall("how does the release bot push tags", project="infra")
        assert recalled[0]["id"] == old_data["leaky"]

    def test_credential_inside_a_long_document(
        self, engine: MemoryEngine, tmp_settings: MyelinSettings
    ) -> None:
        paragraph = "The deployment runbook describes each step of a release. " * 12
        old = MemoryEngine(tmp_settings.model_copy(update={"secret_scan": "off"}))
        old.store(paragraph + "\n\n" + self.NOTE + "\n\n" + paragraph)
        old.close()

        engine.scan_credentials(fix=True)

        assert self.TOKEN not in self._everything_on_disk(engine)

    def test_clean_directory_reports_nothing(self, engine: MemoryEngine) -> None:
        engine.store("Deploys go out on Tuesdays after the release review")
        assert engine.scan_credentials(fix=True) == {
            "scanned": 1,
            "found": [],
            "fixed": False,
        }


class TestMemories:
    def test_empty_store_has_no_memories(self, engine: MemoryEngine) -> None:
        assert engine.memories() == []

    def test_each_memory_carries_content_and_metadata(
        self, engine: MemoryEngine
    ) -> None:
        stored = engine.store(
            "The billing service retries failed card charges three times",
            project="billing",
            agent_id="bot",
        )
        [memory] = engine.memories()
        assert memory["id"] == stored["id"]
        assert memory["content"].startswith("The billing service retries")
        assert memory["project"] == "billing"
        assert memory["agent_id"] == "bot"


class TestLifecycle:
    def test_warm_up_runs_without_error(self, engine: MemoryEngine) -> None:
        engine.warm_up()
        assert engine._hippocampus is not None

    def test_close_closes_every_opened_store(self, engine: MemoryEngine) -> None:
        from unittest.mock import patch

        engine.store("Open every store by storing and recalling something here")
        engine.recall("something")
        stores = (engine.hebbian, engine.neocortex, engine.thalamus)

        with (
            patch.object(stores[0], "close", wraps=stores[0].close) as hebbian,
            patch.object(stores[1], "close", wraps=stores[1].close) as neocortex,
            patch.object(stores[2], "close", wraps=stores[2].close) as thalamus,
        ):
            engine.close()

        for closed in (hebbian, neocortex, thalamus):
            closed.assert_called_once()
        assert engine._hippocampus is None
        assert engine._hebbian is None
        assert engine._neocortex is None
        assert engine._thalamus is None

    def test_close_stops_a_running_decay_timer(
        self, tmp_settings: MyelinSettings
    ) -> None:
        engine = MemoryEngine(
            tmp_settings.model_copy(update={"decay_interval_hours": 24.0})
        )
        timer = engine.decay_timer
        timer.start()
        assert timer.is_running

        engine.close()

        assert not timer.is_running
        assert engine._decay_timer is None

    def test_close_twice_and_before_use(self, engine: MemoryEngine) -> None:
        engine.close()
        engine.close()

    def test_engine_is_usable_again_after_close(self, engine: MemoryEngine) -> None:
        stored = engine.store("The staging database is restored from backup nightly")
        engine.close()
        assert engine.recall("staging database backup")[0]["id"] == stored["id"]


class TestAgentNamespace:
    """Verify agent_id namespace isolation across store and recall."""

    def test_agent_scoped_memory_not_returned_for_other_agent(
        self, engine: MemoryEngine
    ) -> None:
        """Memories stored under agent-a must not appear for agent-b."""
        engine.store(
            "The OIDC service handles all SSO login flows for agent-a",
            agent_id="agent-a",
        )
        results = engine.recall("OIDC single sign-on", agent_id="agent-b")
        ids = [r["id"] for r in results]
        agent_a_result = engine.recall("OIDC single sign-on", agent_id="agent-a")
        agent_a_ids = [r["id"] for r in agent_a_result]
        # agent-a's memory must not be visible to agent-b
        for aid in agent_a_ids:
            assert aid not in ids

    def test_agent_scoped_memory_returned_for_same_agent(
        self, engine: MemoryEngine
    ) -> None:
        """Memories stored with agent_id are returned for the same agent_id."""
        result = engine.store(
            "The rate limiter uses a sliding-window token bucket algorithm",
            agent_id="copilot-bot",
        )
        stored_id = result["id"]
        results = engine.recall("rate limiting sliding window", agent_id="copilot-bot")
        assert any(r["id"] == stored_id for r in results)

    def test_empty_agent_id_stores_in_global_namespace(
        self, engine: MemoryEngine
    ) -> None:
        """Memories with no agent_id are accessible without an agent filter."""
        result = engine.store("Global shared memory about the API gateway design")
        stored_id = result["id"]
        results = engine.recall("API gateway design")
        assert any(r["id"] == stored_id for r in results)

    def test_agent_id_stored_in_metadata(self, engine: MemoryEngine) -> None:
        """agent_id is persisted in ChromaDB and round-trips correctly."""
        engine.store(
            "The feature flag service uses LaunchDarkly for all products",
            agent_id="scout-bot",
        )
        hc = engine.hippocampus
        all_meta = hc.get_all_metadata()
        scout_mems = [m for m in all_meta if m.get("agent_id") == "scout-bot"]
        assert len(scout_mems) == 1

    def test_no_agent_id_filter_returns_global_memories(
        self, engine: MemoryEngine
    ) -> None:
        """Recalling without agent_id should return memories with no agent_id set."""
        result = engine.store(
            "The deployment pipeline uses ArgoCD for GitOps continuous delivery"
        )
        stored_id = result["id"]
        results = engine.recall("deployment pipeline ArgoCD GitOps")
        assert any(r["id"] == stored_id for r in results)

    def test_agent_recall_includes_shared_memories(self, engine: MemoryEngine) -> None:
        shared = engine.store("Shared convention: every service logs JSON to stdout")
        own = engine.store(
            "Agent note: logging for the billing service is sampled at ten percent",
            agent_id="agent-a",
        )
        ids = {r["id"] for r in engine.recall("service logging", agent_id="agent-a")}
        assert {shared["id"], own["id"]} <= ids

    def test_recall_without_agent_id_excludes_agent_memories(
        self, engine: MemoryEngine
    ) -> None:
        engine.store(
            "Agent A private note: the staging cluster lives in eu-west-3",
            agent_id="agent-a",
        )
        assert engine.recall("where is the staging cluster") == []

    def test_duplicate_check_is_per_namespace(self, engine: MemoryEngine) -> None:
        text = "Our API gateway validates JWT tokens with RS256 from the auth service"
        a = engine.store(text, agent_id="agent-a")
        b = engine.store(text, agent_id="agent-b")
        assert b["status"] == "stored"
        assert engine.store(text, agent_id="agent-b")["status"] == "rejected"

        replaced = engine.store(text, agent_id="agent-b", overwrite=True)
        assert replaced["replaced"] == b["id"]
        recalled = engine.recall("JWT validation", agent_id="agent-a")
        assert [r["id"] for r in recalled] == [a["id"]]

    def test_temporal_query_stays_in_namespace(self, engine: MemoryEngine) -> None:
        from datetime import UTC, datetime, timedelta

        day = datetime.now(UTC) - timedelta(days=3)
        engine.store(
            "Agent A private: we agreed to migrate billing to Stripe",
            agent_id="agent-a",
            tags=day.strftime("%Y/%m/%d (%a) 10:00"),
        )
        query = "what did we decide about billing 3 days ago"
        assert engine.recall(query, agent_id="agent-b") == []
        assert len(engine.recall(query, agent_id="agent-a")) == 1

    def test_pins_respect_namespace_and_project(self, engine: MemoryEngine) -> None:
        other_agent = engine.store(
            "Agent A identity: prefers terse answers, works in payments",
            agent_id="agent-a",
        )
        other_project = engine.store(
            "Payments runbook: refunds above 500 EUR need a second approver",
            project="payments",
        )
        shared = engine.store("Team rule: never commit directly to the main branch")
        for stored in (other_agent, other_project, shared):
            engine.pin(stored["id"])
        engine.store(
            "Search service uses BM25 with a custom analyzer for product titles",
            agent_id="agent-b",
            project="search",
        )

        results = engine.recall("search ranking", agent_id="agent-b", project="search")
        pinned = {r["id"] for r in results if r["pinned"]}
        assert pinned == {shared["id"]}


def _backdate(engine: MemoryEngine, memory_id: str, days: int) -> None:
    """Rewrite a memory's last_accessed so it looks idle for *days*."""
    from datetime import UTC, datetime, timedelta

    coll = engine.hippocampus._collection
    meta = dict(coll.get(ids=[memory_id], include=["metadatas"])["metadatas"][0])
    meta["last_accessed"] = (datetime.now(UTC) - timedelta(days=days)).isoformat()
    coll.update(ids=[memory_id], metadatas=[meta])


class TestRecallCorrectnessRegressions:
    """Bugs found in the November 2026 review — each failed before its fix."""

    def test_pinned_memory_survives_decay_sweep(self, engine: MemoryEngine) -> None:
        pinned = engine.store("The database password rotates every ninety days.")
        unpinned = engine.store("Lunch on Friday was at the noodle place downtown.")
        engine.pin(pinned["id"])
        _backdate(engine, pinned["id"], 400)
        _backdate(engine, unpinned["id"], 400)

        result = engine.decay_sweep()

        assert result == {"pruned": 1, "remaining": 1}
        assert engine.status()["pinned_count"] == 1

    def test_recall_returns_many_results_from_one_scope(
        self, engine: MemoryEngine
    ) -> None:
        facts = [
            "Auth tokens are JWTs signed with RS256 that expire after fifteen minutes.",
            "Refresh tokens are rotated on every use and stored hashed in Postgres.",
            "The login endpoint is rate-limited to five attempts per minute per IP.",
            "Password hashing uses argon2id with a memory cost of 64 MiB.",
            "Session cookies are HttpOnly, Secure, and SameSite=Lax.",
            "OAuth login supports Google and GitHub through the PKCE flow.",
        ]
        for fact in facts:
            engine.store(fact, project="web", scope="auth")

        assert len(engine.recall("how does auth work", n_results=5)) == 5
        assert len(engine.recall("how does auth work", n_results=5, scope="auth")) == 5

    def test_relative_date_query_with_date_tagged_memory(
        self, engine: MemoryEngine
    ) -> None:
        from datetime import UTC, datetime, timedelta

        tag = (datetime.now(UTC) - timedelta(days=3)).strftime("%Y/%m/%d (%a) 10:00")
        stored = engine.store(
            "We agreed to migrate billing to Stripe and retire the old invoicer.",
            tags=tag,
        )

        # recall passes an aware reference date; session dates are naive.
        results = engine.recall("what did we decide about billing 3 days ago")

        assert [r["id"] for r in results] == [stored["id"]]


class TestTemporalRecallForOrdinaryMemories:
    def test_days_ago_query_prefers_memory_stored_that_day(
        self, engine: MemoryEngine
    ) -> None:
        """No date tag needed: the day a memory was stored is its date."""
        from datetime import datetime, timedelta

        old = engine.store("We decided the billing service moves to the new queue")
        engine.store("We decided the billing service keeps its nightly export job")
        engine.store("We decided the billing service gets a second on-call rotation")
        # Rewrite `old` as if it had been stored three days ago.
        hc = engine.hippocampus
        then = datetime.now().astimezone() - timedelta(days=3)
        hc._collection.update(
            ids=[old["id"]],
            metadatas=[
                {"created_at": then.isoformat(), "session_date": then.toordinal()}
            ],
        )

        results = engine.recall("what did we decide about billing 3 days ago")
        assert results[0]["id"] == old["id"]

    def test_yesterday_query_prefers_memory_stored_yesterday(
        self, engine: MemoryEngine
    ) -> None:
        """Memories stored today are not "yesterday"."""
        from datetime import datetime, timedelta

        # Three decisions worded alike; only the last was made yesterday.
        engine.store("We decided search results will boost products that are in stock")
        engine.store("We decided the search team owns the synonym list from now on")
        old = engine.store(
            "We decided search queries are logged without user identifiers"
        )
        then = datetime.now().astimezone() - timedelta(days=1)
        engine.hippocampus._collection.update(
            ids=[old["id"]],
            metadatas=[
                {"created_at": then.isoformat(), "session_date": then.toordinal()}
            ],
        )

        results = engine.recall("what did we decide about search yesterday")
        assert results[0]["id"] == old["id"]


class TestDamagedIndex:
    """A directory an older release left with memories that have no vector."""

    def test_status_says_so_and_a_reindex_repairs_it(
        self, tmp_settings: MyelinSettings
    ) -> None:
        damage(tmp_settings.data_dir)
        engine = MemoryEngine(tmp_settings)
        try:
            status = engine.status()
            assert status["memory_count"] == 24
            assert status["vector_index"] == (
                "damaged: 20 memories or summaries have no vector and cannot be "
                "found; run `myelin reindex`"
            )
            with pytest.raises(DamagedIndexError, match="run `myelin reindex`"):
                engine.recall(memory(20))
            with pytest.raises(DamagedIndexError):
                engine.store("The on-call rota changes every Thursday at 10:00")

            engine.reindex()

            assert engine.status()["vector_index"] == "ok"
            assert engine.recall(memory(20))[0]["content"] == memory(20)
            stored = engine.store("The on-call rota changes every Thursday at 10:00")
            assert stored["status"] == "stored"
        finally:
            engine.close()

    def test_a_healthy_directory_is_ok(self, engine: MemoryEngine) -> None:
        engine.store("The on-call rota changes every Thursday at 10:00")

        assert engine.status()["vector_index"] == "ok"


class TestReindex:
    STAGING = "The staging database is restored from the nightly snapshot at 04:00 UTC"
    CACHE = "Search results are cached in Redis for ten minutes"

    def test_everything_that_refers_to_a_memory_still_fits(
        self, engine: MemoryEngine
    ) -> None:
        staging = engine.store(self.STAGING, project="ops")
        engine.store(self.CACHE, project="search")
        engine.pin(staging["id"], label="ops")
        engine.recall("when is staging restored")

        report = engine.reindex()

        assert report["memories"] == 2
        assert report["summaries"] == 2
        assert report["embedding_model"] == engine.cfg.embedding_model
        assert report["seconds"] >= 0
        status = engine.status()
        assert status["memory_count"] == 2
        assert status["pinned_count"] == 1
        assert status["schema_version"] == status["schema_version_supported"]
        top = engine.recall("when is staging restored")[0]
        assert top["id"] == staging["id"]
        assert top["content"] == self.STAGING
        assert top["pinned"] is True
        assert top["access_count"] >= 1  # the recall before the reindex
        cached = engine.recall("how long are search results cached", project="search")
        assert cached[0]["content"] == self.CACHE

    def test_the_same_model_gives_the_same_vectors(self, engine: MemoryEngine) -> None:
        """So a reindex of a healthy directory changes no recall result."""
        import numpy as np

        for note in (self.STAGING, self.CACHE, "Deploys need two approvals"):
            engine.store(note)

        def vectors() -> dict[str, Any]:
            stored = engine.hippocampus._collection.get(include=["embeddings"])
            return dict(zip(stored["ids"], stored["embeddings"]))

        before = vectors()

        engine.reindex()

        after = vectors()
        assert after.keys() == before.keys()
        for memory_id, vector in before.items():
            assert np.allclose(after[memory_id], vector, atol=1e-6)


class TestBackup:
    STAGING = "The staging database is restored from the nightly snapshot at 04:00 UTC"
    CACHE = "Search results are cached in Redis for ten minutes"

    @staticmethod
    def _open(cfg: MyelinSettings, data_dir: Path) -> MemoryEngine:
        return MemoryEngine(cfg.model_copy(update={"data_dir": data_dir}))

    def test_the_copy_is_a_working_data_directory(
        self, engine: MemoryEngine, tmp_settings: MyelinSettings, tmp_path: Path
    ) -> None:
        staging = engine.store(self.STAGING, project="ops")
        engine.store(self.CACHE, project="search")
        engine.pin(staging["id"], label="ops")
        engine.recall("when is staging restored")

        report = engine.backup(tmp_path / "backup")

        assert report["destination"] == str(tmp_path / "backup")
        copy = self._open(tmp_settings, tmp_path / "backup")
        try:
            status = copy.status()
            assert status["memory_count"] == 2
            assert status["pinned_count"] == 1
            assert status["schema_version"] == status["schema_version_supported"]
            top = copy.recall("when is staging restored")[0]
            assert top["id"] == staging["id"]
            assert top["content"] == self.STAGING
            assert top["pinned"] is True
            assert top["access_count"] >= 1  # the recall before the backup
        finally:
            copy.close()

    def test_the_original_carries_on_and_the_copy_does_not_follow_it(
        self, engine: MemoryEngine, tmp_settings: MyelinSettings, tmp_path: Path
    ) -> None:
        engine.store(self.STAGING)
        engine.backup(tmp_path / "backup")
        engine.store(self.CACHE)

        assert engine.status()["memory_count"] == 2
        copy = self._open(tmp_settings, tmp_path / "backup")
        try:
            assert copy.status()["memory_count"] == 1
        finally:
            copy.close()

    def test_this_engines_own_stores_wait_for_the_backup(
        self,
        engine: MemoryEngine,
        tmp_settings: MyelinSettings,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The backup takes a turn on the directory like any other user of
        it, so a store that arrives while the index is copied waits."""
        from myelin import backup

        engine.store(self.STAGING)
        late = threading.Thread(target=engine.store, args=(self.CACHE,))
        still_waiting: list[bool] = []
        copy_chroma = backup._copy_chroma

        def copy_with_a_store_arriving(src: Path, dst: Path) -> None:
            late.start()
            late.join(timeout=0.5)
            still_waiting.append(late.is_alive())
            copy_chroma(src, dst)

        monkeypatch.setattr(backup, "_copy_chroma", copy_with_a_store_arriving)
        engine.backup(tmp_path / "backup")
        late.join(timeout=60)

        assert still_waiting == [True]
        assert engine.status()["memory_count"] == 2
        copy = self._open(tmp_settings, tmp_path / "backup")
        try:
            assert copy.status()["memory_count"] == 1
        finally:
            copy.close()

    def test_a_backup_alone_opens_no_store(
        self, engine: MemoryEngine, tmp_settings: MyelinSettings, tmp_path: Path
    ) -> None:
        """`myelin backup` copies files; it loads neither ChromaDB nor a model."""
        import subprocess
        import sys

        engine.store(self.STAGING)
        engine.close()
        code = (
            "import sys\n"
            "from pathlib import Path\n"
            "from myelin.config import MyelinSettings\n"
            "from myelin.engine import MemoryEngine\n"
            f"cfg = MyelinSettings(data_dir=Path({str(tmp_settings.data_dir)!r}))\n"
            f"MemoryEngine(cfg).backup(Path({str(tmp_path / 'backup')!r}))\n"
            "heavy = {'torch', 'sentence_transformers', 'chromadb'}\n"
            "heavy &= set(sys.modules)\n"
            "sys.exit(f'loaded: {sorted(heavy)}' if heavy else 0)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr[-500:]
        assert (tmp_path / "backup" / "chroma" / "chroma.sqlite3").is_file()


class TestModelsLoadOnFirstUse:
    def test_housekeeping_does_not_load_the_models(self, tmp_path: Path) -> None:
        """status, pin, decay, consolidate and forget never embed anything."""
        import subprocess
        import sys

        code = (
            "import sys\n"
            "from pathlib import Path\n"
            "from myelin.config import MyelinSettings\n"
            "from myelin.engine import MemoryEngine\n"
            f"engine = MemoryEngine(MyelinSettings(data_dir=Path({str(tmp_path)!r})))\n"
            "engine.status(); engine.pin('missing'); engine.decay_sweep()\n"
            "engine.consolidate(); engine.forget('missing'); engine.stats()\n"
            "heavy = {'torch', 'sentence_transformers'} & set(sys.modules)\n"
            "sys.exit(f'loaded: {sorted(heavy)}' if heavy else 0)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr[-500:]
