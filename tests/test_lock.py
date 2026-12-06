"""Tests for DataDirLock: how Myelin processes take turns on a data directory."""

from __future__ import annotations

import multiprocessing
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from myelin.lock import DataDirLock, DataDirLockedError

# ---------------------------------------------------------------------------
# Module-level child functions — must be at module scope so they are
# picklable by the 'spawn' multiprocessing start method.
# ---------------------------------------------------------------------------


def _child_try_lock(path: str, result_queue: multiprocessing.Queue) -> None:  # type: ignore[type-arg]
    """Try to acquire the lock; put 'acquired' or 'locked' into the queue."""
    try:
        DataDirLock(Path(path)).acquire()
        result_queue.put("acquired")
    except DataDirLockedError:
        result_queue.put("locked")


def _child_acquire_and_die(path: str) -> None:
    """Acquire the lock then exit abruptly (simulates a crash)."""
    lock = DataDirLock(Path(path))
    lock.acquire()
    # Intentional abrupt exit — simulates crash, no atexit
    os._exit(0)


def _child_announce_a_change_and_die(path: str) -> None:
    """Take the lock, announce a change, then crash before making it."""
    lock = DataDirLock(Path(path))
    lock.acquire()
    lock.advance()
    os._exit(0)


class TestDataDirLockBasic:
    def test_acquire_and_release(self, tmp_path: Path) -> None:
        lock = DataDirLock(tmp_path)
        lock.acquire()
        lock.release()
        # Lock file should exist after release
        assert (tmp_path / "myelin.lock").exists()

    def test_context_manager(self, tmp_path: Path) -> None:
        with DataDirLock(tmp_path):
            pass  # Should not raise

    def test_creates_data_dir(self, tmp_path: Path) -> None:
        nested = tmp_path / "a" / "b" / "c"
        with DataDirLock(nested):
            assert nested.exists()

    def test_double_release_is_safe(self, tmp_path: Path) -> None:
        lock = DataDirLock(tmp_path)
        lock.acquire()
        lock.release()
        lock.release()  # Should not raise

    def test_reacquire_after_release(self, tmp_path: Path) -> None:
        lock = DataDirLock(tmp_path)
        lock.acquire()
        lock.release()
        # Can re-acquire the same lock after releasing
        lock.acquire()
        lock.release()


class TestDataDirLockExclusion:
    def test_second_acquire_raises(self, tmp_path: Path) -> None:
        """Two DataDirLock instances on the same dir — second must fail."""
        lock1 = DataDirLock(tmp_path)
        lock2 = DataDirLock(tmp_path)
        lock1.acquire()
        try:
            with pytest.raises(DataDirLockedError):
                lock2.acquire()
        finally:
            lock1.release()

    def test_context_manager_exclusion(self, tmp_path: Path) -> None:
        with DataDirLock(tmp_path):
            with pytest.raises(DataDirLockedError):
                DataDirLock(tmp_path).acquire()

    def test_released_lock_can_be_taken(self, tmp_path: Path) -> None:
        lock1 = DataDirLock(tmp_path)
        lock1.acquire()
        lock1.release()

        lock2 = DataDirLock(tmp_path)
        lock2.acquire()  # Should succeed now
        lock2.release()

    def test_different_dirs_dont_interfere(self, tmp_path: Path) -> None:
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        with DataDirLock(dir_a):
            with DataDirLock(dir_b):  # Different dir — should not raise
                pass

    @pytest.mark.skipif(sys.platform == "win32", reason="fork not available on Windows")
    def test_cross_process_exclusion(self, tmp_path: Path) -> None:
        """A child process must not be able to acquire a lock held by the parent."""
        # Use 'spawn' so the child starts a clean single-threaded interpreter.
        # 'fork' in a multi-threaded process (background worker thread) risks
        # inheriting lock state and causing deadlocks in the child.
        ctx = multiprocessing.get_context("spawn")

        lock = DataDirLock(tmp_path)
        lock.acquire()
        try:
            q: multiprocessing.Queue = ctx.Queue()  # type: ignore[type-arg]
            p = ctx.Process(target=_child_try_lock, args=(str(tmp_path), q))
            p.start()
            p.join(timeout=10)
            assert not p.is_alive(), "child process timed out"
            result = q.get_nowait()
            assert result == "locked", f"expected 'locked', got {result!r}"
        finally:
            lock.release()

    @pytest.mark.skipif(sys.platform == "win32", reason="fork not available on Windows")
    def test_lock_released_on_process_death(self, tmp_path: Path) -> None:
        """After a child process dies (crash), the lock must be releaseable."""
        # Use 'spawn' to avoid forking a multi-threaded process (see above).
        ctx = multiprocessing.get_context("spawn")

        p = ctx.Process(target=_child_acquire_and_die, args=(str(tmp_path),))
        p.start()
        p.join(timeout=10)
        assert p.exitcode == 0

        # The OS should have released the flock on process exit
        # Wait a tiny moment for the OS to clean up
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            try:
                lock = DataDirLock(tmp_path)
                lock.acquire()
                lock.release()
                break
            except DataDirLockedError:
                time.sleep(0.05)
        else:
            pytest.fail("Lock was not released after child process death")


class TestWaitingForTheLock:
    def test_waits_until_the_holder_is_done(self, tmp_path: Path) -> None:
        holder = DataDirLock(tmp_path)
        holder.acquire()
        threading.Timer(0.2, holder.release).start()

        started = time.monotonic()
        waiter = DataDirLock(tmp_path)
        waiter.acquire(wait_seconds=10)
        waited = time.monotonic() - started
        waiter.release()

        assert 0.15 < waited < 5

    def test_gives_up_after_the_wait(self, tmp_path: Path) -> None:
        with DataDirLock(tmp_path):
            started = time.monotonic()
            with pytest.raises(DataDirLockedError, match=r"more than 0\.2 seconds"):
                DataDirLock(tmp_path).acquire(wait_seconds=0.2)
            assert 0.2 <= time.monotonic() - started < 5

    def test_a_failed_wait_leaves_the_holder_alone(self, tmp_path: Path) -> None:
        holder = DataDirLock(tmp_path)
        holder.acquire()
        with pytest.raises(DataDirLockedError):
            DataDirLock(tmp_path).acquire(wait_seconds=0.05)
        with pytest.raises(DataDirLockedError):
            DataDirLock(tmp_path).acquire()  # still held
        holder.release()


class TestNobodyIsStarved:
    def test_a_waiter_gets_in_between_two_turns_of_a_busy_holder(
        self, tmp_path: Path
    ) -> None:
        """A long import takes the lock again microseconds after giving it
        back.  A waiter that only looks every few milliseconds would never
        find it free."""
        stop = threading.Event()
        turns = 0

        def import_for_a_long_time() -> None:
            nonlocal turns
            busy = DataDirLock(tmp_path)
            while not stop.is_set():
                busy.acquire(wait_seconds=10)
                time.sleep(0.005)
                busy.release()
                turns += 1

        importer = threading.Thread(target=import_for_a_long_time)
        importer.start()
        try:
            time.sleep(0.1)
            waits = []
            for _ in range(5):
                started = time.monotonic()
                with_a_turn = DataDirLock(tmp_path)
                with_a_turn.acquire(wait_seconds=10)
                waits.append(time.monotonic() - started)
                with_a_turn.release()
                time.sleep(0.02)
        finally:
            stop.set()
            importer.join(timeout=10)

        assert max(waits) < 0.25, waits
        assert turns > 10  # ... and the importer kept going too


class TestGeneration:
    """The mark a process leaves before it changes vectors, so that the
    others know to reload their copy of the index."""

    def test_empty_until_somebody_changes_something(self, tmp_path: Path) -> None:
        with DataDirLock(tmp_path) as lock:
            assert lock.generation() == ""

    def test_the_next_holder_reads_the_mark_that_was_left(self, tmp_path: Path) -> None:
        with DataDirLock(tmp_path) as first:
            mark = first.advance()
            assert first.generation() == mark
        with DataDirLock(tmp_path) as second:
            assert second.generation() == mark

    def test_every_change_leaves_a_different_mark(self, tmp_path: Path) -> None:
        with DataDirLock(tmp_path) as lock:
            marks = {lock.advance() for _ in range(5)}
            assert len(marks) == 5
            assert lock.generation() in marks

    def test_only_the_holder_may_read_or_leave_a_mark(self, tmp_path: Path) -> None:
        lock = DataDirLock(tmp_path)
        with pytest.raises(RuntimeError, match="not held"):
            lock.generation()
        with pytest.raises(RuntimeError, match="not held"):
            lock.advance()

    @pytest.mark.skipif(sys.platform == "win32", reason="fork not available on Windows")
    def test_a_holder_that_dies_half_way_has_still_announced_it(
        self, tmp_path: Path
    ) -> None:
        """The mark is left before the change, not after it: whatever the
        dead process got done, the others reload and see it."""
        with DataDirLock(tmp_path) as lock:
            before = lock.advance()

        ctx = multiprocessing.get_context("spawn")
        child = ctx.Process(
            target=_child_announce_a_change_and_die, args=(str(tmp_path),)
        )
        child.start()
        child.join(timeout=10)
        assert child.exitcode == 0

        lock = DataDirLock(tmp_path)
        lock.acquire(wait_seconds=5)
        try:
            assert lock.generation() not in ("", before)
        finally:
            lock.release()
