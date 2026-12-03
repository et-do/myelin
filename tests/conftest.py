"""Shared test fixtures."""

from __future__ import annotations

import time
from collections.abc import Callable, Generator
from pathlib import Path

import pytest

from myelin.config import MyelinSettings
from myelin.engine import MemoryEngine
from myelin.recall.activation import HebbianTracker
from myelin.store.hippocampus import Hippocampus


@pytest.fixture()
def set_timezone(monkeypatch: pytest.MonkeyPatch) -> Generator[Callable[[str], None]]:
    """Switch the process's local timezone for one test.

    Takes a POSIX ``TZ`` string, which needs no tz database: the sign is
    inverted, so ``"PST8"`` is UTC-8 and ``"JST-9"`` is UTC+9.
    """
    if not hasattr(time, "tzset"):
        pytest.skip("needs time.tzset (not available on Windows)")

    def _set(tz: str) -> None:
        monkeypatch.setenv("TZ", tz)
        time.tzset()

    yield _set
    monkeypatch.undo()
    time.tzset()


@pytest.fixture()
def tmp_settings(tmp_path: Path) -> MyelinSettings:
    """MyelinSettings pointing at a disposable temp directory."""
    return MyelinSettings(data_dir=tmp_path / ".myelin")


@pytest.fixture()
def hippocampus(tmp_settings: MyelinSettings) -> Hippocampus:
    """Hippocampus backed by a temp ChromaDB, isolated per test."""
    return Hippocampus(cfg=tmp_settings)


@pytest.fixture()
def engine(tmp_settings: MyelinSettings) -> Generator[MemoryEngine]:
    """A memory engine on a disposable data directory, closed after the test."""
    engine = MemoryEngine(tmp_settings)
    yield engine
    engine.close()


@pytest.fixture()
def hebbian_tracker(tmp_path: Path) -> Generator[HebbianTracker]:
    """HebbianTracker backed by a temp SQLite DB, auto-closed after test."""
    tracker = HebbianTracker(db_path=tmp_path / "test.db")
    yield tracker
    tracker.close()
