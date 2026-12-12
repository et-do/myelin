"""Copy a data directory while clients are using it.

A data directory holds three kinds of files, and each has its own safe way
of being copied while a server may be writing to it:

- Myelin's SQLite stores (co-access links, pins, the entity graph, the sync
  registry).  SQLite's backup API copies a consistent snapshot, including
  what is still in the write-ahead log.
- ChromaDB's database, ``chroma/chroma.sqlite3``.  The same, taken while
  this module holds the database's write lock.
- ChromaDB's vector index: plain files next to that database, rewritten in
  place.  They are copied under the same write lock.

Myelin processes take turns on ChromaDB (:mod:`myelin.lock`), and the backup
takes a turn like any of them, so none is in the middle of an operation
while the files are copied.  The rest guards against a process that does
not take turns, such as one that still runs an older release.

Every ChromaDB write begins in its database, so no client can start one
while the lock is held; clients wait and carry on afterwards.  A write that
had already begun can still save the index files.  ChromaDB saves them
first and records that in the database afterwards, so the copied database
never claims more than the copied index holds, and ChromaDB replays the
difference from its log when it opens the copy.  What remains is a save
that rewrites the files while they are being copied; that shows in their
size and modification time, and they are then copied again.

Nothing here imports ChromaDB or opens a store.
"""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any

from .lock import DataDirLock, DataDirLockedError

_SQLITE_HEADER = b"SQLite format 3\x00"
# Belong to a database that is open somewhere; the backup API reads through them.
_SQLITE_SIDE_FILES = ("-wal", "-shm", "-journal")
# The lock files say who holds the directory now, not what is in it.
_NOT_DATA = ("myelin.lock", "myelin.lock.queue")

_CHROMA_DATABASE = "chroma.sqlite3"
# How long to wait for a client that is in the middle of a write.
_LOCK_WAIT_SECONDS = 30.0
# Longer than a file system's timestamp step (10 ms at most on local disks),
# so that two saves cannot leave the same modification time.
_SETTLE_SECONDS = 0.05
_COPY_ATTEMPTS = 10


class BackupError(Exception):
    """No backup was made.  Nothing is left at the destination."""


def backup_data_dir(data_dir: Path, dest: Path) -> dict[str, Any]:
    """Copy *data_dir* to the new directory *dest* and report what was copied.

    The copy is a complete data directory: put it in place of the original
    to restore it.  It is built under a temporary name next to *dest* and
    renamed when it is complete and its databases have passed SQLite's
    integrity check, so *dest* never holds half a backup.
    """
    data_dir = data_dir.expanduser().resolve()
    dest = dest.expanduser().resolve()
    database = data_dir / "chroma" / _CHROMA_DATABASE
    if not database.is_file():
        raise BackupError(f"{data_dir} holds no Myelin data")
    if dest == data_dir or data_dir in dest.parents:
        raise BackupError("the destination is inside the data directory")
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise BackupError(f"{dest} already exists and is not empty")

    started = time.monotonic()
    dest.parent.mkdir(parents=True, exist_ok=True)
    work = Path(
        tempfile.mkdtemp(prefix=f"{dest.name}.", suffix=".partial", dir=dest.parent)
    )
    turn = DataDirLock(data_dir)
    try:
        _copy_top_level(data_dir, work)
        try:
            turn.acquire(_LOCK_WAIT_SECONDS)
        except DataDirLockedError as exc:
            raise BackupError(str(exc).rstrip(".")) from exc
        try:
            _copy_chroma(data_dir / "chroma", work / "chroma")
        finally:
            turn.release()
        _check_databases(work)
        if dest.exists():
            dest.rmdir()
        work.rename(dest)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise

    files = [p for p in dest.rglob("*") if p.is_file()]
    return {
        "destination": str(dest),
        "files": len(files),
        "bytes": sum(p.stat().st_size for p in files),
        "seconds": round(time.monotonic() - started, 2),
    }


def _is_sqlite(path: Path) -> bool:
    with path.open("rb") as f:
        return f.read(len(_SQLITE_HEADER)) == _SQLITE_HEADER


def _copy_sqlite(src: Path, dst: Path) -> None:
    """Copy one database as it stands at this moment, whoever else has it open."""
    source = sqlite3.connect(str(src), timeout=_LOCK_WAIT_SECONDS)
    target = sqlite3.connect(str(dst))
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()


def _copy_top_level(data_dir: Path, work: Path) -> None:
    """Everything in the data directory except ChromaDB's folder."""
    for entry in sorted(data_dir.iterdir()):
        name = entry.name
        if name == "chroma" or name in _NOT_DATA or name.endswith(_SQLITE_SIDE_FILES):
            continue
        if entry.is_dir():
            shutil.copytree(entry, work / name)
        elif _is_sqlite(entry):
            _copy_sqlite(entry, work / name)
        else:
            shutil.copy2(entry, work / name)


def _copy_chroma(src: Path, dst: Path) -> None:
    """ChromaDB's database and index files, as one consistent set."""
    dst.mkdir()
    database = src / _CHROMA_DATABASE
    lock = sqlite3.connect(
        str(database), timeout=_LOCK_WAIT_SECONDS, isolation_level=None
    )
    try:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise BackupError(
                f"another process kept the memory database locked for "
                f"{_LOCK_WAIT_SECONDS:g} seconds; try again"
            ) from exc
        try:
            _copy_index_files(src, dst)
            _copy_sqlite(database, dst / _CHROMA_DATABASE)
        finally:
            lock.execute("ROLLBACK")
    finally:
        lock.close()


def _index_state(src: Path) -> dict[Path, tuple[int, int]]:
    """Size and modification time of every index file, by relative path."""
    state = {}
    for path in sorted(src.rglob("*")):
        if path.is_file() and not path.name.startswith(_CHROMA_DATABASE):
            stat = path.stat()
            state[path.relative_to(src)] = (stat.st_size, stat.st_mtime_ns)
    return state


def _copy_index_files(src: Path, dst: Path) -> None:
    """Copy the index files; again if a save rewrote them meanwhile.

    Call with ChromaDB's write lock held, so that no new write can begin.
    """
    for _ in range(_COPY_ATTEMPTS):
        before = _index_state(src)
        # A write made in the same timestamp step as the state just read
        # would not show in it.  After this pause such a write is part of
        # the copy, and any later one changes a timestamp.
        time.sleep(_SETTLE_SECONDS)
        for relative in before:
            target = dst / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / relative, target)
        if _index_state(src) == before:
            return
    raise BackupError(
        "the vector index kept changing while it was being copied; try again"
    )


def _check_databases(root: Path) -> None:
    """Run SQLite's integrity check on every database in the copy."""
    for path in sorted(root.rglob("*")):
        if not path.is_file() or not _is_sqlite(path):
            continue
        conn = sqlite3.connect(str(path))
        try:
            result = conn.execute("PRAGMA quick_check").fetchone()[0]
        except sqlite3.DatabaseError as exc:
            result = str(exc)
        finally:
            conn.close()
        if result != "ok":
            raise BackupError(f"the copy of {path.name} is damaged: {result}")
