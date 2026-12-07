"""Several processes on one data directory.

Every editor starts its own server, so one directory with several processes
on it is the normal case.  ChromaDB's embedded client assumes it is alone:
it loads the vector index once, never looks at what another process adds,
and saves its own copy over the files (see :mod:`myelin.lock`).
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from myelin.lock import DataDirLock, DataDirLockedError
from myelin.store import hippocampus as hippocampus_module
from myelin.store.hippocampus import Hippocampus
from tests.store.peer_process import open_store, save_index_every, unreadable_vectors

_REPO = Path(__file__).parents[2]

COFFEE = "The office coffee machine is descaled on the first Friday of each month"
DEPLOY_KEY = "The deploy key for the staging cluster is rotated every 30 days"


class Peer:
    """Another process that has the directory open (see peer_process.py)."""

    def __init__(self, data_dir: Path) -> None:
        self._process = subprocess.Popen(
            [sys.executable, "-m", "tests.store.peer_process", str(data_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            cwd=_REPO,
        )
        assert self._process.stdout is not None
        assert self._process.stdout.readline().strip() == "ready"

    def ask(self, do: str, **arguments: Any) -> dict[str, Any]:
        answer = self._answer(do, arguments)
        assert "error" not in answer, answer["error"]
        return answer

    def refusal(self, do: str, **arguments: Any) -> str:
        """The error the other process answers with."""
        error: str = self._answer(do, arguments)["error"]
        return error

    def _answer(self, do: str, arguments: dict[str, Any]) -> dict[str, Any]:
        assert self._process.stdin is not None and self._process.stdout is not None
        self._process.stdin.write(json.dumps({"do": do, **arguments}) + "\n")
        self._process.stdin.flush()
        answer: dict[str, Any] = json.loads(self._process.stdout.readline())
        return answer

    def close(self) -> None:
        assert self._process.stdin is not None
        self._process.stdin.close()
        self._process.wait(timeout=30)


@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "data"


@pytest.fixture()
def peer(data_dir: Path) -> Iterator[Peer]:
    """A process that opened the directory first and has used it."""
    peer = Peer(data_dir)
    peer.ask("store", text=COFFEE)
    peer.ask("recall", query="coffee machine")
    yield peer
    peer.close()


def _memory(n: int, who: str) -> str:
    """Text that shares no word with any other, so none is taken for a duplicate."""
    return " ".join(f"{who}{n}word{i}" for i in range(8))


class TestWhatAnotherProcessDidIsSeen:
    def test_a_memory_it_stored_is_recalled(self, peer: Peer, data_dir: Path) -> None:
        mine = open_store(data_dir)
        assert mine.store(DEPLOY_KEY) is not None

        answer = peer.ask("recall", query="how often is the deploy key rotated")

        assert answer["found"][0] == DEPLOY_KEY
        assert answer["reloads"] == 1

    def test_a_memory_it_forgot_is_gone(self, peer: Peer, data_dir: Path) -> None:
        mine = open_store(data_dir)
        memory = mine.store(DEPLOY_KEY)
        assert memory is not None
        assert DEPLOY_KEY in peer.ask("recall", query="deploy key rotated")["found"]

        assert mine.forget(memory.id)

        assert peer.ask("recall", query="deploy key rotated")["found"] == [COFFEE]
        assert peer.ask("count")["count"] == 1

    def test_and_this_process_sees_what_the_other_did(
        self, peer: Peer, data_dir: Path
    ) -> None:
        mine = open_store(data_dir)
        assert mine.recall("coffee machine")[0].memory.content == COFFEE

        peer.ask("store", text=DEPLOY_KEY)

        found = mine.recall("how often is the deploy key rotated")
        assert found[0].memory.content == DEPLOY_KEY


class TestNoVectorIsLost:
    def test_two_processes_that_both_store_past_an_index_save(
        self, data_dir: Path
    ) -> None:
        """Each process saves its copy of the index over the files after a
        number of writes.  A copy that lacked the other's vectors used to
        erase them for good: the database still listed the memories, and
        nothing could read or find them."""
        save_index_every(data_dir, records=20)
        peer = Peer(data_dir)
        mine = open_store(data_dir)
        try:
            for n in range(30):
                assert mine.store(_memory(n, "mine")) is not None
                assert peer.ask("store", text=_memory(n, "peer"))["id"] is not None
        finally:
            peer.close()
        mine.close()

        fresh = open_store(data_dir)

        assert fresh.count() == 60
        assert unreadable_vectors(fresh) == 0
        for who in ("mine", "peer"):
            for n in (0, 12, 29):
                assert fresh.recall(_memory(n, who))[0].memory.content == _memory(
                    n, who
                )


class TestReloadingOnlyWhenNeeded:
    def test_a_process_on_its_own_never_reloads(
        self, data_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reloads: list[None] = []
        monkeypatch.setattr(
            Hippocampus, "_release_client", lambda _self: reloads.append(None)
        )
        mine = open_store(data_dir)

        memory = mine.store(DEPLOY_KEY)
        assert memory is not None
        mine.store(COFFEE)
        mine.recall("deploy key")
        mine.count()
        mine.forget(memory.id)
        mine.recall("coffee machine")

        assert reloads == []

    def test_a_recall_elsewhere_does_not_cost_a_reload(
        self, peer: Peer, data_dir: Path
    ) -> None:
        """Recall writes too (access counts), but only metadata, which
        ChromaDB reads from its database every time."""
        mine = open_store(data_dir)
        assert mine.recall("coffee machine")[0].memory.content == COFFEE

        assert peer.ask("recall", query="coffee machine")["reloads"] == 0


class TestSeveralStoresInOneProcess:
    """ChromaDB keeps one copy of a directory's index per process, shared by
    every client the process has on it, and loads it again only when all of
    them are closed."""

    def test_they_see_each_other_without_reloading(
        self, data_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reloads: list[None] = []
        monkeypatch.setattr(
            Hippocampus, "_release_client", lambda _self: reloads.append(None)
        )
        first = open_store(data_dir)
        second = open_store(data_dir)

        assert first.store(DEPLOY_KEY) is not None
        assert second.store(COFFEE) is not None

        assert second.recall("deploy key rotated")[0].memory.content == DEPLOY_KEY
        assert first.recall("coffee machine")[0].memory.content == COFFEE
        assert reloads == []

    def test_a_reload_that_a_second_store_prevents_is_an_error(
        self, peer: Peer, data_dir: Path
    ) -> None:
        """Without the error the process would go on with a copy that lacks
        the other process's memories, and save it over theirs."""
        first = open_store(data_dir)
        second = open_store(data_dir)

        peer.ask("store", text=DEPLOY_KEY)

        with pytest.raises(RuntimeError, match="one store"):
            first.recall("deploy key rotated")
        with pytest.raises(RuntimeError, match="one store"):
            second.store("The quarterly report is due on the last working day")

        second.close()
        assert first.recall("deploy key rotated")[0].memory.content == DEPLOY_KEY

    def test_a_closed_store_is_opened_again_by_its_next_operation(
        self, peer: Peer, data_dir: Path
    ) -> None:
        mine = open_store(data_dir)
        mine.close()
        peer.ask("store", text=DEPLOY_KEY)

        assert mine.recall("deploy key rotated")[0].memory.content == DEPLOY_KEY

    def test_a_store_that_fails_to_open_does_not_keep_the_directory(
        self, peer: Peer, data_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(_collection: object) -> None:
            raise OSError("disk full")

        with monkeypatch.context() as patched:
            patched.setattr(hippocampus_module, "migrate", fail)
            with pytest.raises(OSError, match="disk full"):
                open_store(data_dir)
        mine = open_store(data_dir)

        peer.ask("store", text=DEPLOY_KEY)

        assert mine.recall("deploy key rotated")[0].memory.content == DEPLOY_KEY


class TestTakingTurns:
    def test_an_operation_waits_for_the_directory(
        self, data_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mine = open_store(data_dir)
        monkeypatch.setattr(hippocampus_module, "_TURN_WAIT_SECONDS", 0.2)

        with (
            DataDirLock(data_dir),
            pytest.raises(DataDirLockedError, match=r"more than 0\.2 seconds"),
        ):
            mine.count()

        assert mine.count() == 0

    def test_an_operation_inside_another_takes_one_turn(self, data_dir: Path) -> None:
        mine = open_store(data_dir)
        with mine._turn():
            assert mine.count() == 0
            assert mine.store(DEPLOY_KEY) is not None
        # ... and the turn was given back.
        with DataDirLock(data_dir):
            pass
