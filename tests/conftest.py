"""Shared test fixtures."""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

# pytest-xdist runs the suite in one process per core.  Left alone, torch in
# each of them also starts one thread per core, so N processes run N x N
# compute threads on N cores and spend most of their time waiting for each
# other: the suite took 8 minutes that way and under 5 with this limit.  It
# has to be set before torch is first imported, hence here at the top.  A
# single-process run (-p no:xdist) keeps every core.
if os.environ.get("PYTEST_XDIST_WORKER"):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

import pytest

from myelin.config import MyelinSettings
from myelin.engine import MemoryEngine
from myelin.recall.activation import HebbianTracker
from myelin.store.hippocampus import Hippocampus


class _SharedModel:
    """One loaded model, used by every store of this test process.

    Stores in different threads may call it at the same time, which a real
    store never does with its own copy, so calls go through a lock.
    """

    def __init__(self, model: Any) -> None:
        self._model = model
        self._lock = threading.Lock()

    def encode(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._model.encode(*args, **kwargs)

    def predict(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._model.predict(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


_shared_models: dict[tuple[str, str], _SharedModel] = {}
_shared_models_lock = threading.Lock()


def _load_once(real: type) -> Callable[..., Any]:
    """A stand-in for a model class that loads each named model only once."""

    def load(name: str, *args: Any, **kwargs: Any) -> Any:
        if args or kwargs:  # an unusual construction: give it its own model
            return real(name, *args, **kwargs)
        with _shared_models_lock:
            key = (real.__name__, name)
            if key not in _shared_models:
                _shared_models[key] = _SharedModel(real(name))
            return _shared_models[key]

    return load


@pytest.fixture(autouse=True)
def _models_load_once_per_process() -> None:
    """Share the embedding model and the cross-encoder between tests.

    Every store loads its own copy of both (about 0.6 s each), and most tests
    build a fresh store, so the suite spent minutes loading the same two
    models.  From the moment sentence-transformers has been imported in this
    process, its two model classes hand out one shared instance per model
    name.  Nothing is imported here, so tests that never touch a model stay
    fast, and a test that patches either class still sees its own patch.
    """
    st = sys.modules.get("sentence_transformers")
    if st is None:
        return
    for attr in ("SentenceTransformer", "CrossEncoder"):
        real = getattr(st, attr)
        if isinstance(real, type):
            setattr(st, attr, _load_once(real))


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
