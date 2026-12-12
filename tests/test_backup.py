"""Tests for copying a data directory while it is in use (myelin.backup)."""

from __future__ import annotations

import os
import shutil
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from myelin import backup
from myelin.backup import BackupError, backup_data_dir
from myelin.lock import DataDirLock, DataDirLockedError
from myelin.sqlite import connect

INDEX = Path("chroma") / "segment-1" / "data_level0.bin"


def _rows(path: Path) -> list[str]:
    conn = sqlite3.connect(str(path))
    try:
        return [r[0] for r in conn.execute("SELECT value FROM items ORDER BY rowid")]
    finally:
        conn.close()


def _database(path: Path, *values: str) -> None:
    """A database in SQLite's default journal mode, as ChromaDB's is."""
    conn = sqlite3.connect(str(path))
    with conn:
        conn.execute("CREATE TABLE items (value TEXT)")
        conn.executemany("INSERT INTO items VALUES (?)", [(v,) for v in values])
    conn.close()


@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    """The layout of a real data directory, without ChromaDB or models."""
    data = tmp_path / "data"
    (data / INDEX).parent.mkdir(parents=True)
    (data / INDEX).write_bytes(b"index v1")
    _database(data / "chroma" / "chroma.sqlite3", "memory one", "memory two")
    _database(data / "neocortex.db", "an entity")
    return data


def _leftovers(dest: Path) -> list[str]:
    return sorted(p.name for p in dest.parent.iterdir() if p.name.startswith(dest.name))


class TestWhatIsCopied:
    def test_databases_and_index_files(self, data_dir: Path, tmp_path: Path) -> None:
        dest = tmp_path / "backup"
        report = backup_data_dir(data_dir, dest)

        assert _rows(dest / "chroma" / "chroma.sqlite3") == ["memory one", "memory two"]
        assert _rows(dest / "neocortex.db") == ["an entity"]
        assert (dest / INDEX).read_bytes() == b"index v1"
        assert report["destination"] == str(dest)
        assert report["files"] == 3
        assert report["bytes"] == sum(
            p.stat().st_size for p in dest.rglob("*") if p.is_file()
        )
        assert _leftovers(dest) == ["backup"]

    def test_rows_still_in_the_write_ahead_log(
        self, data_dir: Path, tmp_path: Path
    ) -> None:
        # A server keeps its stores open, so recent writes sit in the -wal
        # file next to the database, which a copy of the file would miss.
        store = connect(data_dir / "hebbian.db")
        with store:
            store.execute("CREATE TABLE items (value TEXT)")
            store.execute("INSERT INTO items VALUES ('recalled together')")
        try:
            assert (data_dir / "hebbian.db-wal").stat().st_size > 0
            backup_data_dir(data_dir, tmp_path / "backup")
        finally:
            store.close()

        assert _rows(tmp_path / "backup" / "hebbian.db") == ["recalled together"]

    def test_files_that_describe_open_connections_are_left_out(
        self, data_dir: Path, tmp_path: Path
    ) -> None:
        (data_dir / "myelin.lock").write_text("1234")
        (data_dir / "neocortex.db-wal").write_bytes(b"")
        (data_dir / "neocortex.db-shm").write_bytes(b"")
        (data_dir / "chroma" / "chroma.sqlite3-journal").write_bytes(b"")

        dest = tmp_path / "backup"
        backup_data_dir(data_dir, dest)

        copied = sorted(
            str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file()
        )
        assert copied == [
            str(Path("chroma") / "chroma.sqlite3"),
            str(INDEX),
            "neocortex.db",
        ]

    def test_anything_else_in_the_directory_comes_along(
        self, data_dir: Path, tmp_path: Path
    ) -> None:
        (data_dir / "notes.txt").write_text("mine")
        (data_dir / "extras").mkdir()
        (data_dir / "extras" / "file.bin").write_bytes(b"\x00\x01")

        dest = tmp_path / "backup"
        backup_data_dir(data_dir, dest)

        assert (dest / "notes.txt").read_text() == "mine"
        assert (dest / "extras" / "file.bin").read_bytes() == b"\x00\x01"

    def test_an_empty_folder_is_an_acceptable_destination(
        self, data_dir: Path, tmp_path: Path
    ) -> None:
        dest = tmp_path / "backup"
        dest.mkdir()
        backup_data_dir(data_dir, dest)
        assert (dest / INDEX).is_file()


class TestRefusals:
    def test_destination_that_holds_something(
        self, data_dir: Path, tmp_path: Path
    ) -> None:
        dest = tmp_path / "backup"
        dest.mkdir()
        (dest / "last-week.txt").write_text("keep me")

        with pytest.raises(BackupError, match="not empty"):
            backup_data_dir(data_dir, dest)

        assert [p.name for p in dest.iterdir()] == ["last-week.txt"]
        assert _leftovers(dest) == ["backup"]

    def test_destination_inside_the_data_directory(self, data_dir: Path) -> None:
        with pytest.raises(BackupError, match="inside the data directory"):
            backup_data_dir(data_dir, data_dir / "backups" / "today")
        assert not (data_dir / "backups").exists()

    def test_directory_without_data(self, tmp_path: Path) -> None:
        (tmp_path / "empty" / "chroma").mkdir(parents=True)
        with pytest.raises(BackupError, match="holds no Myelin data"):
            backup_data_dir(tmp_path / "empty", tmp_path / "backup")
        assert not (tmp_path / "backup").exists()


class TestFailures:
    def test_nothing_is_left_behind(
        self, data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(_root: Path) -> None:
            raise BackupError("stopped half way")

        monkeypatch.setattr(backup, "_check_databases", fail)
        dest = tmp_path / "backup"

        with pytest.raises(BackupError, match="stopped half way"):
            backup_data_dir(data_dir, dest)

        assert _leftovers(dest) == []

    def test_a_damaged_copy_is_rejected(
        self, data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = backup._copy_sqlite

        def damage(src: Path, dst: Path) -> None:
            real(src, dst)
            if dst.name == "neocortex.db":
                size = dst.stat().st_size
                with dst.open("r+b") as f:  # keep the header, wreck the pages
                    f.seek(100)
                    f.write(b"\xff" * (size - 100))

        monkeypatch.setattr(backup, "_copy_sqlite", damage)
        dest = tmp_path / "backup"

        with pytest.raises(BackupError, match=r"neocortex\.db is damaged"):
            backup_data_dir(data_dir, dest)

        assert _leftovers(dest) == []

    def test_a_database_that_stays_locked_is_reported(
        self, data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(backup, "_LOCK_WAIT_SECONDS", 0.2)
        writer = sqlite3.connect(
            str(data_dir / "chroma" / "chroma.sqlite3"), isolation_level=None
        )
        writer.execute("BEGIN IMMEDIATE")
        try:
            with pytest.raises(BackupError, match="locked"):
                backup_data_dir(data_dir, tmp_path / "backup")
        finally:
            writer.execute("ROLLBACK")
            writer.close()

        assert _leftovers(tmp_path / "backup") == []


class TestTakesItsTurn:
    """Myelin processes take turns on ChromaDB's files (myelin.lock)."""

    def test_the_index_is_copied_while_the_backup_holds_the_directory(
        self, data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = backup._copy_chroma
        held: list[bool] = []

        def is_the_directory_taken(src: Path, dst: Path) -> None:
            try:
                DataDirLock(data_dir).acquire()
                held.append(False)
            except DataDirLockedError:
                held.append(True)
            real(src, dst)

        monkeypatch.setattr(backup, "_copy_chroma", is_the_directory_taken)
        backup_data_dir(data_dir, tmp_path / "backup")

        assert held == [True]
        with DataDirLock(data_dir):  # given back afterwards
            pass

    def test_a_directory_that_stays_taken_is_reported(
        self, data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(backup, "_LOCK_WAIT_SECONDS", 0.2)
        dest = tmp_path / "backup"

        with (
            DataDirLock(data_dir),
            pytest.raises(BackupError, match=r"more than 0\.2 seconds\.  Try") as error,
        ):
            backup_data_dir(data_dir, dest)

        # The command prints the text as a sentence and ends it itself.
        assert str(error.value).count("Try again") == 1
        assert not str(error.value).endswith(".")

        assert _leftovers(dest) == []


class TestWhileAClientIsWriting:
    """ChromaDB's index files are rewritten in place and have no snapshot of
    their own.  They are safe to copy only while no client can start a write
    and none that had started is still saving them."""

    def test_no_write_can_start_while_the_index_is_copied(
        self, data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        database = str(data_dir / "chroma" / "chroma.sqlite3")
        real = backup._copy_index_files
        attempts: list[str] = []

        def try_to_write(src: Path, dst: Path) -> None:
            client = sqlite3.connect(database, timeout=0, isolation_level=None)
            try:
                client.execute("BEGIN IMMEDIATE")
                client.execute("ROLLBACK")
                attempts.append("allowed")
            except sqlite3.OperationalError as exc:
                attempts.append(str(exc))
            finally:
                client.close()
            real(src, dst)

        monkeypatch.setattr(backup, "_copy_index_files", try_to_write)
        backup_data_dir(data_dir, tmp_path / "backup")

        assert attempts == ["database is locked"]
        # ... and the lock is gone afterwards.
        client = sqlite3.connect(database, timeout=0)
        with client:
            client.execute("INSERT INTO items VALUES ('memory three')")
        client.close()

    @pytest.mark.parametrize(
        "rewritten",
        [b"index v2, now longer", b"index v2"],
        ids=["size changes", "same size"],
    )
    def test_index_files_saved_during_the_copy_are_copied_again(
        self,
        rewritten: bytes,
        data_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        copies = _rewrite_source_after_copy(monkeypatch, data_dir, [rewritten])
        dest = tmp_path / "backup"

        backup_data_dir(data_dir, dest)

        assert (dest / INDEX).read_bytes() == rewritten
        assert copies() == 2

    def test_an_index_that_never_settles_is_reported(
        self, data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(backup, "_COPY_ATTEMPTS", 3)
        saves = [b"save %d" % n for n in range(10)]
        copies = _rewrite_source_after_copy(monkeypatch, data_dir, saves)
        dest = tmp_path / "backup"

        with pytest.raises(BackupError, match="kept changing"):
            backup_data_dir(data_dir, dest)

        assert copies() == 3
        assert _leftovers(dest) == []


def _rewrite_source_after_copy(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, saves: list[bytes]
) -> Callable[[], int]:
    """Stand in for a client that saves the index right after it was copied.

    Each copy of the index file is followed by the next entry of *saves*
    being written to the original.  Returns a function that tells how often
    the file was copied.
    """
    monkeypatch.setattr(backup, "_SETTLE_SECONDS", 0)
    real = shutil.copy2
    pending = list(saves)
    copied = 0

    def copy_then_save(src: Any, dst: Any) -> Any:
        nonlocal copied
        result = real(src, dst)
        if Path(src) == data_dir / INDEX:
            copied += 1
            if pending:
                before = Path(src).stat().st_mtime_ns
                Path(src).write_bytes(pending.pop(0))
                # A later save has a later timestamp, whatever the clock's step.
                os.utime(src, ns=(before + 1_000_000_000, before + 1_000_000_000))
        return result

    monkeypatch.setattr(backup.shutil, "copy2", copy_then_save)
    return lambda: copied
