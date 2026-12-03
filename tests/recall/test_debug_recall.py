"""Tests for engine.debug_recall() and the debug-recall CLI command."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from myelin.config import MyelinSettings
from myelin.engine import MemoryEngine


@pytest.fixture(autouse=True)
def _isolate(tmp_settings: MyelinSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI builds its own engine from these settings."""
    monkeypatch.setattr("myelin.cli.settings", tmp_settings)


# ---------------------------------------------------------------------------
# engine.debug_recall — unit tests
# ---------------------------------------------------------------------------


class TestDoDebugRecallEmpty:
    def test_returns_structure_on_empty_store(self, engine: MemoryEngine) -> None:
        result = engine.debug_recall("what auth approach did we pick?")
        assert result["query"] == "what auth approach did we pick?"
        assert result["memory_count"] == 0
        assert result["results"] == []
        assert "query_plan" in result
        assert "gate_check" in result
        assert "filters_applied" in result

    def test_query_plan_infers_memory_type(self, engine: MemoryEngine) -> None:
        result = engine.debug_recall("what did we decide about auth?")
        assert result["query_plan"]["memory_type"] == "semantic"

    def test_query_plan_infers_scope(self, engine: MemoryEngine) -> None:
        result = engine.debug_recall("how do we run database migrations?")
        qp = result["query_plan"]
        assert qp["scope_hint"] is not None
        assert "database" in qp["scope_hint"] or "db" in qp["scope_hint"]

    def test_no_filter_when_plan_empty(self, engine: MemoryEngine) -> None:
        result = engine.debug_recall("something about blue elephants")
        fa = result["filters_applied"]
        assert fa["project"] is None
        assert fa["language"] is None

    def test_gate_check_short_query(self, engine: MemoryEngine) -> None:
        result = engine.debug_recall("hi")
        gc = result["gate_check"]
        assert gc["would_store"] is False
        assert "too short" in gc["reason"]

    def test_gate_check_normal_query(self, engine: MemoryEngine) -> None:
        result = engine.debug_recall("what database approach did we choose for auth?")
        gc = result["gate_check"]
        # long enough to pass length check (no existing memories for dedup)
        assert gc["would_store"] is True
        assert gc["reason"] == "ok"


class TestDoDebugRecallWithMemories:
    def test_result_count_respects_n(self, engine: MemoryEngine) -> None:
        for i in range(5):
            engine.store(
                f"The project uses PostgreSQL for persistent storage of user data {i}"
            )
        result = engine.debug_recall("database storage", n_results=3)
        assert len(result["results"]) <= 3

    def test_results_have_required_fields(self, engine: MemoryEngine) -> None:
        engine.store("We decided to use JWT with RS256 for the authentication service")
        result = engine.debug_recall("JWT authentication decision", n_results=5)
        assert len(result["results"]) >= 1
        r = result["results"][0]
        assert "rank" in r
        assert "id" in r
        assert "final_score" in r
        assert "bi_encoder_sim" in r
        assert "ce_score" in r
        assert "hebbian_weight" in r
        assert "memory_type" in r
        assert "access_count" in r
        assert "content_preview" in r

    def test_rank_is_sequential(self, engine: MemoryEngine) -> None:
        for i in range(3):
            engine.store(
                "Memory about authentication and JWT tokens "
                f"approach {i} used in the service"
            )
        result = engine.debug_recall("authentication JWT")
        ranks = [r["rank"] for r in result["results"]]
        assert ranks == list(range(1, len(ranks) + 1))

    def test_bi_encoder_sim_is_in_range(self, engine: MemoryEngine) -> None:
        engine.store(
            "We decided to use PostgreSQL as the primary database for the service"
        )
        result = engine.debug_recall("database PostgreSQL decision", n_results=5)
        for r in result["results"]:
            if r["bi_encoder_sim"] is not None:
                assert 0.0 <= r["bi_encoder_sim"] <= 1.1  # slight headroom for float

    def test_ce_score_present_when_reranker_enabled(self, engine: MemoryEngine) -> None:
        engine.store("We decided to use JWT with RS256 for the authentication service")
        result = engine.debug_recall("JWT auth decision", n_results=5)
        assert len(result["results"]) >= 1
        # CE score should be present (reranker is enabled by default)
        r1 = result["results"][0]
        assert r1["ce_score"] is not None

    def test_hebbian_weight_zero_for_fresh_memories(self, engine: MemoryEngine) -> None:
        engine.store("We decided to use JWT with RS256 for the authentication service")
        engine.store("Redis is used for session caching in the production environment")
        result = engine.debug_recall("authentication caching")
        # Freshly stored memories have never been co-recalled, so weight is 0
        for r in result["results"]:
            assert r["hebbian_weight"] == 0.0

    def test_content_preview_truncated(self, engine: MemoryEngine) -> None:
        long_content = "A" * 300 + " suffix that makes it long"
        engine.store(long_content)
        result = engine.debug_recall("A" * 50)
        if result["results"]:
            preview = result["results"][0]["content_preview"]
            assert len(preview) <= 155  # 150 chars + "..."

    def test_memory_count_reflects_store(self, engine: MemoryEngine) -> None:
        engine.store("First memory about deployment and CI/CD pipelines")
        engine.store("Second memory about authentication and JWT tokens")
        result = engine.debug_recall("deployment")
        assert result["memory_count"] >= 2

    def test_explicit_filters_appear_in_output(self, engine: MemoryEngine) -> None:
        engine.store(
            "JWT RS256 authentication decision",
            project="myapp",
            scope="auth",
        )
        result = engine.debug_recall(
            "JWT authentication", project="myapp", scope="auth"
        )
        fa = result["filters_applied"]
        assert fa["project"] == "myapp"
        assert fa["scope"] == "auth"
        # When explicit scope is given, auto_scope should be None
        assert fa["auto_scope"] is None

    def test_auto_filters_when_no_explicit(self, engine: MemoryEngine) -> None:
        engine.store("We use Redis for session caching in production")
        result = engine.debug_recall("how does authentication work?")
        fa = result["filters_applied"]
        # auto filters are set from query plan (may be None if not inferred)
        assert "auto_memory_type" in fa
        assert "auto_scope" in fa


# ---------------------------------------------------------------------------
# The recorded steps
# ---------------------------------------------------------------------------


class TestDebugRecallSteps:
    """debug_recall reports what the recall itself recorded."""

    def _seed(self, engine: MemoryEngine) -> None:
        engine.store("We decided to use JWT with RS256 for the authentication service")
        engine.store("Redis is used for session caching in the production environment")
        engine.store("The deploy pipeline runs on ArgoCD with canary releases")

    def test_steps_start_at_similarity_and_end_at_the_final_score(
        self, engine: MemoryEngine
    ) -> None:
        self._seed(engine)
        top = engine.debug_recall("JWT authentication decision")["results"][0]
        steps = top["steps"]
        assert steps[0]["stage"] == "similarity"
        assert steps[0]["score"] == top["bi_encoder_sim"]
        assert steps[-1]["score"] == top["final_score"]

    def test_reranker_step_carries_the_cross_encoder_score(
        self, engine: MemoryEngine
    ) -> None:
        self._seed(engine)
        for r in engine.debug_recall("JWT authentication decision")["results"]:
            reranked = [s for s in r["steps"] if s["stage"].endswith("reranker")]
            assert reranked, r["steps"]
            assert reranked[-1]["signal"] == r["ce_score"]

    def test_names_the_search_each_result_was_kept_from(
        self, engine: MemoryEngine
    ) -> None:
        self._seed(engine)
        for r in engine.debug_recall("JWT authentication decision")["results"]:
            probes = [s["stage"] for s in r["steps"] if s["stage"].startswith("probe_")]
            assert len(probes) == 1
            assert probes[0] in {"probe_query", "probe_keywords", "probe_expanded"}

    def test_reports_the_run_without_scoring_anything_again(
        self, engine: MemoryEngine
    ) -> None:
        """It used to embed the query and run the cross-encoder a second time."""
        self._seed(engine)
        hc = engine.hippocampus
        assert hc._reranker is not None
        calls = {"rerank": 0, "encode": 0}
        rerank, encode = hc._reranker.rerank, hc._embedder.encode

        def counting_rerank(query: str, passages: list[str]) -> list[float]:
            calls["rerank"] += 1
            return rerank(query, passages)

        def counting_encode(*args: object, **kwargs: object) -> object:
            calls["encode"] += 1
            return encode(*args, **kwargs)

        with (
            patch.object(hc._reranker, "rerank", counting_rerank),
            patch.object(hc._embedder, "encode", counting_encode),
        ):
            hc.recall("JWT authentication decision", agent_id="")
            plain = dict(calls)
            calls.update(rerank=0, encode=0)
            engine.debug_recall("JWT authentication decision")

        assert calls == plain

    def test_co_access_step_appears_after_memories_were_recalled_together(
        self, engine: MemoryEngine
    ) -> None:
        engine.store("We use JWT RS256 tokens for authentication in the service")
        engine.store("The auth service validates tokens on every API request")
        engine.recall("JWT authentication token validation")
        engine.recall("JWT authentication token validation")

        results = engine.debug_recall("JWT authentication")["results"]
        co_access = [
            s for r in results for s in r["steps"] if s["stage"] == "co_access"
        ]
        assert co_access
        assert all(s["signal"] > 0 for s in co_access)


# ---------------------------------------------------------------------------
# Hebbian weight appears after co-recall
# ---------------------------------------------------------------------------


class TestDebugRecallHebbianWeight:
    def test_hebbian_weight_positive_after_co_recall(
        self, engine: MemoryEngine
    ) -> None:
        """After two memories are co-recalled, Hebbian weight should show > 0."""
        engine.store("We use JWT RS256 tokens for authentication in the service")
        engine.store("The auth service validates tokens on every API request")

        # Co-recall to build Hebbian links
        engine.recall("JWT authentication token validation")
        engine.recall("JWT authentication token validation")

        # Now debug-recall should show non-zero Hebbian weight
        result = engine.debug_recall("JWT authentication", n_results=5)
        weights = [r["hebbian_weight"] for r in result["results"]]
        # At least one result should have non-zero weight after co-recall
        assert any(w > 0 for w in weights), (
            f"expected non-zero Hebbian weight, got {weights}"
        )


# ---------------------------------------------------------------------------
# CLI command
# ---------------------------------------------------------------------------


class TestCmdDebugRecall:
    def test_formatted_output(
        self,
        engine: MemoryEngine,
        capsys: pytest.CaptureFixture[str],
        tmp_settings: MyelinSettings,
    ) -> None:
        engine.store("We decided to use JWT with RS256 for the authentication service")
        with patch("sys.argv", ["myelin", "debug-recall", "JWT auth decision"]):
            from myelin.cli import main

            main()
        out = capsys.readouterr().out
        assert "QUERY PLAN" in out
        assert "AMYGDALA GATE" in out
        # Each result lists the stages that scored it.
        assert "embedding similarity" in out
        assert "cross-encoder blend" in out
        assert "RESULTS" in out

    def test_json_flag(
        self,
        engine: MemoryEngine,
        capsys: pytest.CaptureFixture[str],
        tmp_settings: MyelinSettings,
    ) -> None:
        engine.store("We decided to use JWT with RS256 for the authentication service")
        with patch(
            "sys.argv", ["myelin", "debug-recall", "JWT auth decision", "--json"]
        ):
            from myelin.cli import main

            main()
        out = capsys.readouterr().out
        data = json.loads(out)
        assert "query" in data
        assert "results" in data
        assert "query_plan" in data

    def test_no_results_does_not_crash(
        self, capsys: pytest.CaptureFixture[str], tmp_settings: MyelinSettings
    ) -> None:
        with patch("sys.argv", ["myelin", "debug-recall", "anything at all here"]):
            from myelin.cli import main

            main()
        out = capsys.readouterr().out
        assert "No results" in out

    def test_n_flag_limits_results(
        self,
        engine: MemoryEngine,
        capsys: pytest.CaptureFixture[str],
        tmp_settings: MyelinSettings,
    ) -> None:
        for i in range(5):
            engine.store(f"JWT authentication approach used by the service number {i}")
        with patch(
            "sys.argv", ["myelin", "debug-recall", "JWT auth", "-n", "2", "--json"]
        ):
            from myelin.cli import main

            main()
        out = capsys.readouterr().out
        data = json.loads(out)
        assert len(data["results"]) <= 2

    def test_project_filter_flag(
        self,
        engine: MemoryEngine,
        capsys: pytest.CaptureFixture[str],
        tmp_settings: MyelinSettings,
    ) -> None:
        engine.store("JWT RS256 auth approach", project="myapp")
        with patch(
            "sys.argv",
            [
                "myelin",
                "debug-recall",
                "JWT authentication",
                "--project",
                "myapp",
                "--json",
            ],
        ):
            from myelin.cli import main

            main()
        out = capsys.readouterr().out
        data = json.loads(out)
        assert data["filters_applied"]["project"] == "myapp"
