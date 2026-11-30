"""Connection setup shared by the SQLite-backed stores."""

from __future__ import annotations

import sqlite3
from pathlib import Path


def connect(path: Path) -> sqlite3.Connection:
    """Open *path* for use from several threads and several processes.

    Callers serialise access with their own lock and wrap every write in
    ``with conn:`` so it is committed (or rolled back) on the spot — an
    uncommitted write is lost on exit and blocks other server processes
    sharing the data directory.
    """
    conn = sqlite3.connect(str(path), check_same_thread=False, timeout=5.0)
    conn.execute("PRAGMA journal_mode=WAL")
    # Safe with WAL: commits skip the fsync, the file cannot be corrupted.
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn
