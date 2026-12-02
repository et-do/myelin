"""Storage cap (LRU eviction) and auto-decay timer tests.

Covers: LRU eviction, storage cap, DecayTimer (myelin.background).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Generator

import pytest

from myelin.background import DecayTimer
from myelin.config import MyelinSettings
from myelin.engine import MemoryEngine

# ---------------------------------------------------------------------------
# Storage cap — integration tests via engine.store()
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_settings(tmp_settings: MyelinSettings) -> MyelinSettings:
    """Default for this module: no cap, consolidation off."""
    return tmp_settings.model_copy(update={"consolidation_interval": 0})


@pytest.fixture()
def capped(tmp_settings: MyelinSettings) -> Generator[MemoryEngine]:
    """An engine that keeps at most three memories."""
    engine = MemoryEngine(tmp_settings.model_copy(update={"max_memories": 3}))
    yield engine
    engine.close()


class TestStorageCap:
    def test_no_eviction_when_disabled(self, engine: MemoryEngine) -> None:
        """max_memories=0 means no cap — memories accumulate freely."""
        contents = [
            "JWT RS256 authentication approach for the API gateway service",
            "Redis cluster configuration for distributed session caching",
            "PostgreSQL read replicas for scaling analytics queries",
            "Kubernetes pod autoscaling based on CPU and memory metrics",
            "Terraform modules for provisioning AWS VPC and subnets",
        ]
        for c in contents:
            engine.store(c)
        status = engine.status()
        assert status["memory_count"] == 5
        assert status["max_memories"] == 0

    def test_no_eviction_below_cap(self, capped: MemoryEngine) -> None:
        capped.store("JWT RS256 authentication approach for the API service")
        capped.store("PostgreSQL schema design for the users table")
        status = capped.status()
        assert status["memory_count"] == 2

    def test_evicts_lru_when_over_cap(self, capped: MemoryEngine) -> None:
        # Store 4 distinct memories — should trigger eviction (cap=3)
        capped.store("JWT RS256 auth tokens for the authentication service")
        capped.store("Redis cluster used for distributed session caching layer")
        capped.store("PostgreSQL database schema design for users and accounts")
        result = capped.store("Kubernetes deployment with HPA for the web frontend")
        status = capped.status()
        assert status["memory_count"] == 3
        assert result.get("evicted") == 1

    def test_evicted_count_in_store_result(self, capped: MemoryEngine) -> None:
        capped.store("JWT RS256 auth tokens for the authentication service")
        capped.store("Redis cluster used for distributed session caching layer")
        capped.store("PostgreSQL database schema design for users and accounts")
        result = capped.store("Kubernetes deployment with HPA for the web frontend")
        assert result.get("evicted", 0) >= 1

    def test_count_stays_at_cap_after_many_stores(self, capped: MemoryEngine) -> None:
        topics = [
            "JWT RS256 authentication approach",
            "Redis distributed session caching",
            "PostgreSQL schema for users table",
            "Kubernetes HPA deployment config",
            "Terraform VPC provisioning modules",
            "gRPC service mesh configuration",
            "Prometheus alerting rule definitions",
            "Elasticsearch index mapping schema",
            "Kafka consumer group rebalancing",
            "Vault secret rotation policy setup",
        ]
        for t in topics:
            capped.store(t)
        status = capped.status()
        assert status["memory_count"] <= 3

    def test_cap_of_one(self, tmp_settings: MyelinSettings) -> None:
        engine = MemoryEngine(tmp_settings.model_copy(update={"max_memories": 1}))
        engine.store("JWT RS256 authentication approach for the API service")
        engine.store("PostgreSQL schema design for users and accounts table")
        status = engine.status()
        assert status["memory_count"] == 1

    def test_status_reports_max_memories(self, capped: MemoryEngine) -> None:
        status = capped.status()
        assert status["max_memories"] == 3

    def test_no_evicted_key_when_under_cap(self, capped: MemoryEngine) -> None:
        result = capped.store(
            "JWT RS256 authentication for the API service only memory"
        )
        assert "evicted" not in result

    def test_eviction_does_not_affect_new_memory(self, capped: MemoryEngine) -> None:
        """The just-stored memory should survive even if it evicts an older one."""
        capped.store("JWT RS256 authentication approach for the API service")
        capped.store("Redis cluster used for distributed session caching layer")
        capped.store("PostgreSQL database schema design for users and accounts")
        new_result = capped.store(
            "Terraform VPC module provisioning on AWS infrastructure"
        )
        # The new memory's ID is in the store (not evicted)
        assert new_result["status"] in ("stored", "updated")
        status = capped.status()
        assert status["memory_count"] == 3


# ---------------------------------------------------------------------------
# DecayTimer — unit tests
# ---------------------------------------------------------------------------


class TestDecayTimer:
    def test_disabled_when_interval_zero(self) -> None:
        called = threading.Event()
        timer = DecayTimer(fn=called.set, interval_hours=0)
        timer.start()
        assert not timer.is_running
        assert not called.is_set()

    def test_disabled_when_interval_negative(self) -> None:
        timer = DecayTimer(fn=lambda: None, interval_hours=-1)
        timer.start()
        assert not timer.is_running

    def test_start_stop_lifecycle(self) -> None:
        timer = DecayTimer(fn=lambda: None, interval_hours=999)
        timer.start()
        assert timer.is_running
        timer.stop()
        assert not timer.is_running

    def test_start_is_idempotent(self) -> None:
        timer = DecayTimer(fn=lambda: None, interval_hours=999)
        timer.start()
        thread1 = timer._thread
        timer.start()  # second call should be a no-op
        assert timer._thread is thread1
        timer.stop()

    def test_stop_before_start_is_safe(self) -> None:
        timer = DecayTimer(fn=lambda: None, interval_hours=1)
        timer.stop()  # should not raise

    def test_fn_fires_after_interval(self) -> None:
        fired = threading.Event()
        # Use a very short interval (0.05s = 0.05/3600 hours)
        timer = DecayTimer(fn=fired.set, interval_hours=0.05 / 3600)
        timer.start()
        assert fired.wait(timeout=5.0), "decay function did not fire within timeout"
        timer.stop()

    def test_fn_exception_does_not_kill_timer(self) -> None:
        call_count = [0]

        def flaky() -> None:
            call_count[0] += 1
            raise RuntimeError("boom")

        # Short interval so it fires quickly
        timer = DecayTimer(fn=flaky, interval_hours=0.02 / 3600)
        timer.start()
        time.sleep(0.2)  # let it fire a couple times
        assert timer.is_running  # thread should still be alive
        assert call_count[0] >= 1
        timer.stop()

    def test_stop_wakes_sleeping_timer(self) -> None:
        """stop() should return promptly even when timer is mid-sleep."""
        timer = DecayTimer(fn=lambda: None, interval_hours=24)  # very long interval
        timer.start()
        t0 = time.monotonic()
        timer.stop()
        elapsed = time.monotonic() - t0
        assert elapsed < 3.0, f"stop() blocked for {elapsed:.1f}s"


# ---------------------------------------------------------------------------
# DecayTimer — as owned by the engine
# ---------------------------------------------------------------------------


class TestEngineDecayTimer:
    def test_timer_not_running_when_interval_zero(self, engine: MemoryEngine) -> None:
        status = engine.status()
        assert status["decay_timer_running"] is False

    def test_timer_runs_once_started(self, tmp_settings: MyelinSettings) -> None:
        engine = MemoryEngine(
            tmp_settings.model_copy(update={"decay_interval_hours": 24.0})
        )
        # The MCP server starts the timer in its lifespan.
        engine.decay_timer.start()
        try:
            assert engine.status()["decay_timer_running"] is True
        finally:
            engine.close()
        assert engine._decay_timer is None
