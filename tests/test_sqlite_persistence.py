"""The SQLite-backed stores must commit every write as it happens.

Regression tests: writes used to sit in an open transaction for the life of
the server, so Hebbian weights were never saved, pins were lost on a kill,
and a second server on the same data directory could not write.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from myelin.recall.activation import HebbianTracker
from myelin.store.neocortex import SemanticNetwork
from myelin.store.thalamus import ThalamicBuffer

# (store class, a write, table the write lands in)
_STORES: list[tuple[type[Any], Callable[[Any], None], str]] = [
    (HebbianTracker, lambda s: s.reinforce(["a", "b"]), "co_access"),
    (ThalamicBuffer, lambda s: s.pin("m1"), "pinned"),
    (SemanticNetwork, lambda s: s.add_relationship("api", "uses", "db"), "entities"),
]
_IDS = ["hebbian", "thalamus", "neocortex"]


def _count(path: Path, table: str) -> int:
    con = sqlite3.connect(str(path), timeout=0.5)
    try:
        return int(con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    finally:
        con.close()


@pytest.mark.parametrize(("cls", "write", "table"), _STORES, ids=_IDS)
def test_write_is_visible_to_other_connections_immediately(
    tmp_path: Path, cls: type[Any], write: Callable[[Any], None], table: str
) -> None:
    path = tmp_path / "store.db"
    store = cls(db_path=path)
    try:
        write(store)
        # No close(): this is what a killed server leaves behind.
        assert _count(path, table) > 0
    finally:
        store.close()


@pytest.mark.parametrize(("cls", "write", "table"), _STORES, ids=_IDS)
def test_two_servers_can_write_to_the_same_file(
    tmp_path: Path, cls: type[Any], write: Callable[[Any], None], table: str
) -> None:
    path = tmp_path / "store.db"
    first, second = cls(db_path=path), cls(db_path=path)
    try:
        write(first)
        write(second)  # raised "database is locked" before
    finally:
        first.close()
        second.close()


def test_hebbian_weights_survive_restart(tmp_path: Path) -> None:
    path = tmp_path / "hebbian.db"
    tracker = HebbianTracker(db_path=path)
    tracker.reinforce(["a", "b", "c"])
    tracker.close()

    reopened = HebbianTracker(db_path=path)
    try:
        assert reopened.stats()["link_count"] == 3
    finally:
        reopened.close()


def test_pins_usable_from_another_thread(tmp_path: Path) -> None:
    """The decay timer reads pins from its own thread."""
    buffer = ThalamicBuffer(db_path=tmp_path / "thalamus.db")
    seen: list[Any] = []

    def worker() -> None:
        try:
            buffer.pin("m2")
            seen.append(buffer.pinned_count())
        except Exception as exc:
            seen.append(exc)

    try:
        buffer.pin("m1")
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        assert seen == [2]
    finally:
        buffer.close()
