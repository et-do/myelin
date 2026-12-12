"""Taking turns on a data directory.

ChromaDB's embedded client is written for one process.  It loads the vector
index into memory once, never looks at what another process adds, and saves
its own copy over the index files after every thousand records it wrote.
Two processes on one directory therefore do not find each other's memories,
and the second one to save drops the vectors the first one added.

Editors each start their own server, so several processes on one directory
are the normal case.  They take turns:

- A process holds :class:`DataDirLock` for the length of each operation on
  ChromaDB, so only one of them works on it at a time.
- The lock file also carries a *generation*: a mark that the holder renews
  before it changes any vector.  A process that finds another mark than the
  one it last saw closes its ChromaDB client and opens it again, which loads
  what is on disk now.  A process therefore never saves an index that lacks
  somebody else's vectors.

The lock is a file, ``<data_dir>/myelin.lock``, locked through the operating
system (``flock`` on Unix, ``msvcrt.locking`` on Windows), so it is released
when its holder exits, however it exits.  The mark is renewed before the
change rather than after it for the same reason: if the holder dies half
way, the others still see that something changed.

Neither system call can wait with a time limit, so a waiter asks again every
few milliseconds.  On its own that starves it: a process that works through
a long import gives the lock back for microseconds at a time and has it
again before the waiter looks.  A second lock file, ``myelin.lock.queue``,
is therefore taken first and held while waiting for the lock itself.  The
process that just finished has to queue behind whoever is already waiting.

Processes that run a release older than this one do not take turns.  Restart
every client after upgrading.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import TracebackType
from uuid import uuid4

# The first byte of the file is the one that gets locked (Windows refuses
# other handles access to a locked byte), the generation follows it.
_GENERATION_OFFSET = 1
_GENERATION_LENGTH = 32


class DataDirLockedError(RuntimeError):
    """Another process holds the data directory, and kept it past the wait."""


class DataDirLock:
    """Exclusive lock on a data directory, shared by every Myelin process.

    Usage::

        lock = DataDirLock(data_dir)
        lock.acquire(wait_seconds=60)   # raises DataDirLockedError after that
        try:
            ...
        finally:
            lock.release()

    ``with DataDirLock(data_dir):`` takes it without waiting.  The lock is
    not re-entrant: one instance belongs to one holder.
    """

    def __init__(self, data_dir: Path) -> None:
        self._path = data_dir / "myelin.lock"
        self._queue_path = data_dir / "myelin.lock.queue"
        self._fd: int | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def acquire(self, wait_seconds: float = 0.0) -> None:
        """Take the lock, waiting up to *wait_seconds* for other processes.

        Raises :class:`DataDirLockedError` when it is still taken after that.
        """
        self._path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + wait_seconds
        queue_fd = self._open(self._queue_path)
        try:
            self._wait_for(queue_fd, deadline, wait_seconds)
            try:
                fd = self._open(self._path)
                try:
                    self._wait_for(fd, deadline, wait_seconds)
                except BaseException:
                    os.close(fd)
                    raise
            finally:
                _unlock(queue_fd)  # the next in the queue comes forward
        finally:
            os.close(queue_fd)
        self._fd = fd

    @staticmethod
    def _open(path: Path) -> int:
        try:
            # O_BINARY: Windows would otherwise translate what is read.
            flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_BINARY", 0)
            return os.open(str(path), flags)
        except OSError as exc:
            raise DataDirLockedError(f"Cannot open lock file {path}: {exc}") from exc

    def _wait_for(self, fd: int, deadline: float, wait_seconds: float) -> None:
        pause = 0.0002
        while True:
            try:
                _lock_exclusive_nonblocking(fd)
                return
            except OSError:
                if time.monotonic() >= deadline:
                    raise DataDirLockedError(
                        f"Another Myelin process has been working on "
                        f"{self._path.parent} for more than {wait_seconds:g} seconds."
                        f"  Try again when it has finished; `myelin reindex` "
                        f"is the command that takes that long."
                    ) from None
                time.sleep(pause)
                pause = min(pause * 2, 0.002)

    def release(self) -> None:
        """Release the lock and close the file descriptor."""
        if self._fd is None:
            return
        try:
            _unlock(self._fd)
        finally:
            os.close(self._fd)
            self._fd = None

    def generation(self) -> str:
        """The mark left by the last process that changed the vectors.

        Empty when none ever did.  Call while holding the lock.
        """
        fd = self._held()
        os.lseek(fd, _GENERATION_OFFSET, os.SEEK_SET)
        return os.read(fd, _GENERATION_LENGTH).decode("ascii", errors="replace")

    def advance(self) -> str:
        """Leave a new mark and return it.  Call before changing any vector."""
        fd = self._held()
        mark = uuid4().hex
        os.lseek(fd, _GENERATION_OFFSET, os.SEEK_SET)
        os.write(fd, mark.encode("ascii"))
        return mark

    def _held(self) -> int:
        if self._fd is None:
            raise RuntimeError("the data directory lock is not held")
        return self._fd

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> DataDirLock:
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.release()


# ------------------------------------------------------------------
# Platform-specific locking primitives
# ------------------------------------------------------------------

if sys.platform == "win32":
    import msvcrt

    def _lock_exclusive_nonblocking(fd: int) -> None:
        """Attempt a non-blocking exclusive lock on Windows."""
        # Move to byte 0 and lock exactly 1 byte.
        os.lseek(fd, 0, os.SEEK_SET)
        # LK_NBLCK raises OSError immediately if already locked.
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]

else:
    import fcntl

    def _lock_exclusive_nonblocking(fd: int) -> None:
        """Attempt a non-blocking exclusive lock on Unix."""
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)
