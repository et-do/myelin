"""Tests for the MCP server logic in myelin.mcp (do_* functions, not MCP transport)."""

from __future__ import annotations

from pathlib import Path

import pytest

from myelin.config import MyelinSettings
from myelin.mcp import (
    _signal_handler,
    configure,
    do_consolidate,
    do_decay_sweep,
    do_forget,
    do_recall,
    do_status,
    do_store,
    warm_up,
)


@pytest.fixture(autouse=True)
def _isolate_server(tmp_settings: MyelinSettings) -> None:
    """Point the server singletons at a temp directory for each test."""
    configure(tmp_settings)


class TestDoStore:
    def test_stores_valid_content(self) -> None:
        result = do_store("The auth service uses JWT tokens")
        assert result["status"] == "stored"
        assert result["id"] is not None
        assert result["reason"] is None

    def test_rejects_short_content(self) -> None:
        result = do_store("hi")
        assert result["status"] == "rejected"
        assert result["id"] is None
        assert result["reason"] is not None

    def test_rejects_oversized_content(self) -> None:
        result = do_store("x" * 500_001)
        assert result["status"] == "rejected"
        assert result["id"] is None
        assert "limit" in result["reason"]

    def test_response_always_has_stable_keys(self) -> None:
        """Every store response has id, status, and reason regardless of outcome."""
        for content in ["hi", "The auth service uses JWT tokens for sessions"]:
            r = do_store(content)
            assert "id" in r
            assert "status" in r
            assert "reason" in r

    def test_stores_with_metadata(self) -> None:
        result = do_store(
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

    def test_relations_writes_edges_to_neocortex(self) -> None:
        """Explicit relations are stored as neocortex edges immediately."""
        from myelin.mcp import _get_neocortex

        result = do_store(
            "AuthService depends on JWTHelper for token validation",
            relations='[["AuthService", "depends_on", "JWTHelper"]]',
        )
        assert result["status"] == "stored"
        assert result.get("relationships") == 1
        net = _get_neocortex()
        rels = net.get_relationships("AuthService", predicate="depends_on")
        objects = [r["object"] for r in rels]
        assert "jwthelper" in objects

    def test_relations_multiple_triples(self) -> None:
        """Multiple triples are all written."""
        result = do_store(
            "The API gateway routes to AuthService and PaymentService",
            relations=(
                '[["APIGateway","routes_to","AuthService"],'
                '["APIGateway","routes_to","PaymentService"]]'
            ),
        )
        assert result["status"] == "stored"
        assert result.get("relationships") == 2

    def test_relations_invalid_json_is_ignored(self) -> None:
        """Malformed JSON in relations never blocks the store."""
        result = do_store(
            "The cache layer wraps Redis for session storage",
            relations="not valid json at all",
        )
        assert result["status"] == "stored"
        assert result.get("relationships") is None

    def test_relations_not_a_list_is_ignored(self) -> None:
        result = do_store(
            "The cache layer uses Redis for session data persistence",
            relations='{"subject": "A", "predicate": "rel", "object": "B"}',
        )
        assert result["status"] == "stored"
        assert result.get("relationships") is None

    def test_relations_malformed_triple_skipped(self) -> None:
        """Triples with wrong length or non-string values are silently skipped."""
        result = do_store(
            "Scheduler dispatches tasks using Celery for async processing",
            relations='[["OnlyTwo", "items"], ["ValidA", "uses", "ValidB"], [1, 2, 3]]',
        )
        assert result["status"] == "stored"
        # Only the valid triple ("ValidA","uses","ValidB") should be counted
        assert result.get("relationships") == 1

    def test_relations_empty_string_field_skipped(self) -> None:
        """Triples containing empty strings are silently skipped."""
        result = do_store(
            "Worker processes jobs from the task queue using async handlers",
            relations='[["", "uses", "Redis"], ["Worker", "uses", ""]]',
        )
        assert result["status"] == "stored"
        assert result.get("relationships") is None

    def test_relations_on_rejected_store_not_written(self) -> None:
        """Relations must not be written if the store itself is rejected."""
        from myelin.mcp import _get_neocortex

        do_store("hi", relations='[["A", "rel", "B"]]')
        net = _get_neocortex()
        rels = net.get_relationships("A")
        assert rels == []

    def test_store_without_relations_has_no_relationships_key(self) -> None:
        result = do_store("The search service indexes documents using Elasticsearch")
        assert "relationships" not in result


class TestDoRecall:
    def test_recalls_stored_memory(self) -> None:
        do_store("The auth service uses JWT tokens for sessions")
        results = do_recall("authentication")
        assert len(results) >= 1
        assert "JWT" in results[0]["content"]

    def test_recalls_empty_returns_empty(self) -> None:
        results = do_recall("anything at all")
        assert results == []

    def test_oversized_query_returns_empty(self) -> None:
        results = do_recall("x" * 10_001)
        assert results == []

    def test_recall_includes_score(self) -> None:
        do_store("The CI pipeline uses GitHub Actions with pytest")
        results = do_recall("continuous integration")
        assert len(results) >= 1
        assert "score" in results[0]
        assert results[0]["score"] > 0

    def test_recall_filters_by_project(self) -> None:
        do_store("Auth uses JWT tokens for sessions", project="api")
        do_store("Auth uses OAuth tokens for sessions", project="web")
        results = do_recall("authentication", project="api")
        assert len(results) == 1
        assert results[0]["project"] == "api"


class TestDoForget:
    def test_forgets_stored_memory(self) -> None:
        store_result = do_store("Something to forget eventually here")
        forget_result = do_forget(store_result["id"])
        assert forget_result["status"] == "forgotten"

        # Verify it's gone
        status = do_status()
        assert status["memory_count"] == 0

    def test_forget_unknown_id_reports_not_found(self) -> None:
        assert do_forget("does-not-exist")["status"] == "not_found"


class TestDoDecaySweep:
    def test_sweep_on_empty_store(self) -> None:
        result = do_decay_sweep()
        assert result["pruned"] == 0
        assert result["remaining"] == 0

    def test_sweep_keeps_recent_memories(self) -> None:
        do_store("Fresh memory that was just stored today")
        result = do_decay_sweep()
        assert result["pruned"] == 0
        assert result["remaining"] == 1


class TestDoStatus:
    def test_returns_status_fields(self) -> None:
        result = do_status()
        assert "memory_count" in result
        assert "entity_count" in result
        assert "relationship_count" in result
        assert "data_dir" in result
        assert "embedding_model" in result
        assert result["memory_count"] == 0


class TestDoConsolidate:
    def test_consolidate_empty(self) -> None:
        result = do_consolidate()
        assert result["memories_replayed"] == 0
        assert result["entities_found"] == 0
        assert result["relationships_created"] == 0

    def test_consolidate_extracts_entities(self) -> None:
        do_store("Kai Tanaka reviewed the OAuth migration for Project Alpha")
        do_store("Project Alpha uses JWT tokens designed by Kai Tanaka")
        result = do_consolidate()
        assert result["memories_replayed"] >= 1
        assert result["entities_found"] >= 1

    def test_consolidating_repeatedly_changes_nothing(self) -> None:
        """Auto-consolidation replays everything every N stores."""
        from myelin.mcp import _get_neocortex

        do_store("Kai Tanaka reviewed the OAuth migration for Project Alpha")
        do_store("Project Alpha uses JWT tokens designed by Kai Tanaka")
        first = do_consolidate()
        net = _get_neocortex()
        edges = net.db.execute("SELECT * FROM relationships ORDER BY 1, 3").fetchall()

        for _ in range(3):
            assert do_consolidate() == first

        again = net.db.execute("SELECT * FROM relationships ORDER BY 1, 3").fetchall()
        assert again == edges
        assert max(row[3] for row in edges) == 2.0

    def test_forgotten_memory_leaves_the_graph_on_consolidation(self) -> None:
        from myelin.mcp import _get_neocortex

        do_store("Kai Tanaka reviewed the OAuth migration for Project Alpha")
        gone = do_store("Maria Lopez maintains the ChromaDB cluster for search")
        do_consolidate()
        assert _get_neocortex().get_entity("maria lopez") is not None

        do_forget(gone["id"])
        do_consolidate()

        assert _get_neocortex().get_entity("maria lopez") is None
        assert _get_neocortex().get_entity("kai tanaka") is not None


class TestEndToEnd:
    def test_store_recall_forget_cycle(self) -> None:
        # Store
        s1 = do_store("PostgreSQL is the primary database")
        s2 = do_store("Redis is used for caching sessions")
        assert s1["status"] == "stored"
        assert s2["status"] == "stored"

        # Recall
        results = do_recall("database")
        assert len(results) >= 1
        contents = [r["content"] for r in results]
        assert any("PostgreSQL" in c for c in contents)

        # Forget one
        do_forget(s1["id"])
        assert do_status()["memory_count"] == 1

        # Remaining recall should find Redis, not PostgreSQL
        results = do_recall("caching")
        assert len(results) == 1
        assert "Redis" in results[0]["content"]


class TestAutoConsolidation:
    def test_triggers_after_interval_inline(
        self, tmp_path: pytest.TempPathFactory
    ) -> None:
        """When the worker is not running, consolidation falls back to inline."""
        cfg = MyelinSettings(data_dir=tmp_path / ".myelin", consolidation_interval=3)  # type: ignore[arg-type]
        configure(cfg)
        # Worker is not started — inline path is taken.

        # Store 2 — no consolidation yet
        r1 = do_store("Kai Tanaka works on Project Alpha backend")
        assert "consolidation" not in r1
        r2 = do_store("Project Alpha uses JWT tokens for authentication")
        assert "consolidation" not in r2

        # Store 3 — should trigger inline consolidation (worker not running)
        r3 = do_store("Kai Tanaka deployed the OAuth service for Project Alpha")
        assert "consolidation" in r3
        assert r3["consolidation"]["memories_replayed"] >= 1

    def test_disabled_when_interval_zero(
        self, tmp_path: pytest.TempPathFactory
    ) -> None:
        """Setting consolidation_interval=0 disables auto-consolidation."""
        cfg = MyelinSettings(data_dir=tmp_path / ".myelin", consolidation_interval=0)  # type: ignore[arg-type]
        configure(cfg)

        for i in range(5):
            result = do_store(f"Memory number {i} about some topic here")
            assert "consolidation" not in result


class TestDoPinUnpin:
    def test_pin_returns_pinned_status(self) -> None:
        from myelin.mcp import do_pin

        result = do_pin("mem-123", priority=2, label="important")
        assert result["status"] == "pinned"
        assert result["memory_id"] == "mem-123"
        assert result["priority"] == 2

    def test_unpin_existing_memory(self) -> None:
        from myelin.mcp import do_pin, do_unpin

        do_pin("mem-456")
        result = do_unpin("mem-456")
        assert result["status"] == "unpinned"

    def test_unpin_nonexistent_returns_not_found(self) -> None:
        from myelin.mcp import do_unpin

        result = do_unpin("does-not-exist")
        assert result["status"] == "not_found"

    def test_pinned_memories_injected_into_recall(self) -> None:
        from myelin.mcp import do_pin, do_recall

        r = do_store("The load balancer uses nginx with round-robin policy")
        memory_id = r["id"]
        do_pin(memory_id, priority=1)

        # Recall with unrelated query — pinned memory should still appear
        results = do_recall("completely unrelated query about cooking recipes")
        ids = [res["id"] for res in results]
        assert memory_id in ids


class TestDoDecaySweepWithStale:
    def test_sweep_prunes_stale_memories(
        self, tmp_path: pytest.TempPathFactory
    ) -> None:
        """Memories with ancient last_accessed dates are pruned."""
        from unittest.mock import patch

        from myelin.mcp import do_decay_sweep

        do_store("Ancient ephemeral fact that should be pruned by decay")
        memory_id = do_recall("ephemeral fact")[0]["id"]

        # Make find_stale return it as stale
        with patch("myelin.mcp.find_stale", return_value=[memory_id]):
            result = do_decay_sweep()

        assert result["pruned"] == 1
        assert result["remaining"] == 0


class TestDoStoreChunksAndReplace:
    def test_store_long_content_reports_chunks(self) -> None:
        """Multi-chunk content returns chunks count in result."""
        # Use paragraph-split content so chunk_text generates multiple segments
        para1 = "The authentication service processes login requests. " * 10
        para2 = "JWT tokens are validated using RS256 asymmetric keys. " * 10
        long_content = para1 + "\n\n" + para2
        result = do_store(long_content)
        assert result["status"] == "stored"
        assert "chunks" in result
        assert result["chunks"] > 1

    def test_store_overwrite_returns_replaced(self) -> None:
        """store with overwrite=True on near-duplicate returns replaced key."""
        original = "The payment service uses Stripe for card processing"
        updated = "The payment service uses Stripe for all payment processing"
        do_store(original)
        result = do_store(updated, overwrite=True)
        assert result["status"] in ("updated", "stored")
        if result["status"] == "updated":
            assert "replaced" in result


class TestShutdown:
    def test_shutdown_clears_singletons(self) -> None:
        """shutdown() closes and resets all server singletons."""
        import myelin.mcp as srv

        # Trigger initialization
        do_store("Initialize the server singletons by storing something here")
        assert srv._hippocampus is not None

        srv.shutdown()
        assert srv._hippocampus is None
        assert srv._hebbian is None
        assert srv._neocortex is None
        assert srv._thalamus is None

    def test_shutdown_idempotent(self) -> None:
        """Calling shutdown twice does not raise."""
        import myelin.mcp as srv

        srv.shutdown()
        srv.shutdown()  # should not raise


class TestWarmUp:
    def test_warm_up_runs_without_error(self) -> None:
        """warm_up() pre-warms models; must not raise."""
        warm_up()  # covers server.py line 112


class TestSignalHandler:
    def test_signal_handler_raises_system_exit(self) -> None:
        """_signal_handler raises SystemExit on any signal."""
        import pytest as _pytest

        with _pytest.raises(SystemExit):
            _signal_handler(15, None)  # covers server.py line 135


class TestAgentNamespace:
    """Verify agent_id namespace isolation across store and recall."""

    def test_agent_scoped_memory_not_returned_for_other_agent(self) -> None:
        """Memories stored under agent-a must not appear for agent-b."""
        do_store(
            "The OIDC service handles all SSO login flows for agent-a",
            agent_id="agent-a",
        )
        results = do_recall("OIDC single sign-on", agent_id="agent-b")
        ids = [r["id"] for r in results]
        agent_a_result = do_recall("OIDC single sign-on", agent_id="agent-a")
        agent_a_ids = [r["id"] for r in agent_a_result]
        # agent-a's memory must not be visible to agent-b
        for aid in agent_a_ids:
            assert aid not in ids

    def test_agent_scoped_memory_returned_for_same_agent(self) -> None:
        """Memories stored with agent_id are returned for the same agent_id."""
        result = do_store(
            "The rate limiter uses a sliding-window token bucket algorithm",
            agent_id="copilot-bot",
        )
        stored_id = result["id"]
        results = do_recall("rate limiting sliding window", agent_id="copilot-bot")
        assert any(r["id"] == stored_id for r in results)

    def test_empty_agent_id_stores_in_global_namespace(self) -> None:
        """Memories with no agent_id are accessible without an agent filter."""
        result = do_store("Global shared memory about the API gateway design")
        stored_id = result["id"]
        results = do_recall("API gateway design")
        assert any(r["id"] == stored_id for r in results)

    def test_agent_id_stored_in_metadata(self) -> None:
        """agent_id is persisted in ChromaDB and round-trips correctly."""
        from myelin.mcp import _get_hippocampus

        do_store(
            "The feature flag service uses LaunchDarkly for all products",
            agent_id="scout-bot",
        )
        hc = _get_hippocampus()
        all_meta = hc.get_all_metadata()
        scout_mems = [m for m in all_meta if m.get("agent_id") == "scout-bot"]
        assert len(scout_mems) == 1

    def test_no_agent_id_filter_returns_global_memories(self) -> None:
        """Recalling without agent_id should return memories with no agent_id set."""
        result = do_store(
            "The deployment pipeline uses ArgoCD for GitOps continuous delivery"
        )
        stored_id = result["id"]
        results = do_recall("deployment pipeline ArgoCD GitOps")
        assert any(r["id"] == stored_id for r in results)

    def test_agent_recall_includes_shared_memories(self) -> None:
        shared = do_store("Shared convention: every service logs JSON to stdout")
        own = do_store(
            "Agent note: logging for the billing service is sampled at ten percent",
            agent_id="agent-a",
        )
        ids = {r["id"] for r in do_recall("service logging", agent_id="agent-a")}
        assert {shared["id"], own["id"]} <= ids

    def test_recall_without_agent_id_excludes_agent_memories(self) -> None:
        do_store(
            "Agent A private note: the staging cluster lives in eu-west-3",
            agent_id="agent-a",
        )
        assert do_recall("where is the staging cluster") == []

    def test_duplicate_check_is_per_namespace(self) -> None:
        text = "Our API gateway validates JWT tokens with RS256 from the auth service"
        a = do_store(text, agent_id="agent-a")
        b = do_store(text, agent_id="agent-b")
        assert b["status"] == "stored"
        assert do_store(text, agent_id="agent-b")["status"] == "rejected"

        replaced = do_store(text, agent_id="agent-b", overwrite=True)
        assert replaced["replaced"] == b["id"]
        recalled = do_recall("JWT validation", agent_id="agent-a")
        assert [r["id"] for r in recalled] == [a["id"]]

    def test_temporal_query_stays_in_namespace(self) -> None:
        from datetime import UTC, datetime, timedelta

        day = datetime.now(UTC) - timedelta(days=3)
        do_store(
            "Agent A private: we agreed to migrate billing to Stripe",
            agent_id="agent-a",
            tags=day.strftime("%Y/%m/%d (%a) 10:00"),
        )
        query = "what did we decide about billing 3 days ago"
        assert do_recall(query, agent_id="agent-b") == []
        assert len(do_recall(query, agent_id="agent-a")) == 1

    def test_pins_respect_namespace_and_project(self) -> None:
        from myelin.mcp import do_pin

        other_agent = do_store(
            "Agent A identity: prefers terse answers, works in payments",
            agent_id="agent-a",
        )
        other_project = do_store(
            "Payments runbook: refunds above 500 EUR need a second approver",
            project="payments",
        )
        shared = do_store("Team rule: never commit directly to the main branch")
        for stored in (other_agent, other_project, shared):
            do_pin(stored["id"])
        do_store(
            "Search service uses BM25 with a custom analyzer for product titles",
            agent_id="agent-b",
            project="search",
        )

        results = do_recall("search ranking", agent_id="agent-b", project="search")
        pinned = {r["id"] for r in results if r["pinned"]}
        assert pinned == {shared["id"]}

    def test_tools_default_to_configured_agent_id(
        self, tmp_settings: MyelinSettings
    ) -> None:
        import json

        from myelin.mcp import recall, store

        configure(tmp_settings.model_copy(update={"agent_id": "editor-bot"}))
        stored = json.loads(store("The linter config lives in pyproject under ruff"))
        assert do_recall("linter config") == []
        assert [r["id"] for r in json.loads(recall("linter config"))] == [stored["id"]]


def _backdate(memory_id: str, days: int) -> None:
    """Rewrite a memory's last_accessed so it looks idle for *days*."""
    from datetime import UTC, datetime, timedelta

    from myelin.mcp import _get_hippocampus

    coll = _get_hippocampus()._collection
    meta = dict(coll.get(ids=[memory_id], include=["metadatas"])["metadatas"][0])
    meta["last_accessed"] = (datetime.now(UTC) - timedelta(days=days)).isoformat()
    coll.update(ids=[memory_id], metadatas=[meta])


class TestRecallCorrectnessRegressions:
    """Bugs found in the November 2026 review — each failed before its fix."""

    def test_pinned_memory_survives_decay_sweep(self) -> None:
        from myelin.mcp import do_pin

        pinned = do_store("The database password rotates every ninety days.")
        unpinned = do_store("Lunch on Friday was at the noodle place downtown.")
        do_pin(pinned["id"])
        _backdate(pinned["id"], 400)
        _backdate(unpinned["id"], 400)

        result = do_decay_sweep()

        assert result == {"pruned": 1, "remaining": 1}
        assert do_status()["pinned_count"] == 1

    def test_recall_returns_many_results_from_one_scope(self) -> None:
        facts = [
            "Auth tokens are JWTs signed with RS256 that expire after fifteen minutes.",
            "Refresh tokens are rotated on every use and stored hashed in Postgres.",
            "The login endpoint is rate-limited to five attempts per minute per IP.",
            "Password hashing uses argon2id with a memory cost of 64 MiB.",
            "Session cookies are HttpOnly, Secure, and SameSite=Lax.",
            "OAuth login supports Google and GitHub through the PKCE flow.",
        ]
        for fact in facts:
            do_store(fact, project="web", scope="auth")

        assert len(do_recall("how does auth work", n_results=5)) == 5
        assert len(do_recall("how does auth work", n_results=5, scope="auth")) == 5

    def test_relative_date_query_with_date_tagged_memory(self) -> None:
        from datetime import UTC, datetime, timedelta

        tag = (datetime.now(UTC) - timedelta(days=3)).strftime("%Y/%m/%d (%a) 10:00")
        stored = do_store(
            "We agreed to migrate billing to Stripe and retire the old invoicer.",
            tags=tag,
        )

        # do_recall passes an aware reference date; session dates are naive.
        results = do_recall("what did we decide about billing 3 days ago")

        assert [r["id"] for r in results] == [stored["id"]]


class TestTemporalRecallForOrdinaryMemories:
    def test_days_ago_query_prefers_memory_stored_that_day(self) -> None:
        """No date tag needed: the day a memory was stored is its date."""
        from datetime import datetime, timedelta

        from myelin.mcp import _get_hippocampus

        old = do_store("We decided the billing service moves to the new queue")
        do_store("We decided the billing service keeps its nightly export job")
        do_store("We decided the billing service gets a second on-call rotation")
        # Rewrite `old` as if it had been stored three days ago.
        hc = _get_hippocampus()
        then = datetime.now().astimezone() - timedelta(days=3)
        hc._collection.update(
            ids=[old["id"]],
            metadatas=[
                {"created_at": then.isoformat(), "session_date": then.toordinal()}
            ],
        )

        results = do_recall("what did we decide about billing 3 days ago")
        assert results[0]["id"] == old["id"]

    def test_yesterday_query_prefers_memory_stored_yesterday(self) -> None:
        """Memories stored today are not "yesterday"."""
        from datetime import datetime, timedelta

        from myelin.mcp import _get_hippocampus

        # Three decisions worded alike; only the last was made yesterday.
        do_store("We decided search results will boost products that are in stock")
        do_store("We decided the search team owns the synonym list from now on")
        old = do_store("We decided search queries are logged without user identifiers")
        then = datetime.now().astimezone() - timedelta(days=1)
        _get_hippocampus()._collection.update(
            ids=[old["id"]],
            metadatas=[
                {"created_at": then.isoformat(), "session_date": then.toordinal()}
            ],
        )

        results = do_recall("what did we decide about search yesterday")
        assert results[0]["id"] == old["id"]


class TestStartupDoesNotWaitForModels:
    """MCP clients give up on a slow handshake; startup took ~26 s before."""

    def test_importing_server_does_not_load_ml_libraries(self) -> None:
        import subprocess
        import sys

        code = (
            "import sys, myelin.mcp; "
            "heavy = {'torch', 'sentence_transformers', 'chromadb'}; "
            "heavy &= set(sys.modules); "
            "sys.exit(f'loaded at import: {sorted(heavy)}' if heavy else 0)"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr

    def test_housekeeping_does_not_load_the_models(self, tmp_path: Path) -> None:
        """status, pin, decay, consolidate and forget never embed anything."""
        import subprocess
        import sys

        code = (
            "import sys\n"
            "from pathlib import Path\n"
            "from myelin import mcp\n"
            "from myelin.config import MyelinSettings\n"
            f"mcp.configure(MyelinSettings(data_dir=Path({str(tmp_path)!r})))\n"
            "mcp.do_status(); mcp.do_pin('missing'); mcp.do_decay_sweep()\n"
            "mcp.do_consolidate(); mcp.do_forget('missing'); mcp.do_stats()\n"
            "heavy = {'torch', 'sentence_transformers'} & set(sys.modules)\n"
            "sys.exit(f'loaded: {sorted(heavy)}' if heavy else 0)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr[-500:]

    def test_lifespan_yields_while_warm_up_is_still_running(self) -> None:
        import threading
        from unittest.mock import patch

        import anyio

        from myelin.mcp import _lifespan, mcp

        release = threading.Event()
        started = threading.Event()

        def slow_warm_up() -> None:
            started.set()
            release.wait(timeout=30)

        async def enter_lifespan() -> bool:
            async with _lifespan(mcp):
                return not release.is_set()

        with patch("myelin.mcp.warm_up", slow_warm_up):
            try:
                yielded_before_warm_up_finished = anyio.run(enter_lifespan)
            finally:
                release.set()

        assert yielded_before_warm_up_finished
        assert started.wait(timeout=5)
