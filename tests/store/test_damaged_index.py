"""A data directory whose vector index lacks vectors for stored memories.

Releases before 0.7.0 could leave one (see ``damaged_directory.py``).  Such a
memory is never found, and a search of such an index can fail or, as seen
with a directory two real processes had damaged, end the process: ChromaDB
crashed when asked for as many results as there were records.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from myelin.errors import DamagedIndexError
from myelin.store import hippocampus as hippocampus_module
from myelin.store import perirhinal as perirhinal_module
from myelin.store.hippocampus import Hippocampus
from tests.store.damaged_directory import damage
from tests.store.peer_process import WordHashEmbedder, open_store
from tests.store.test_shared_directory import Peer

COFFEE = "The office coffee machine is descaled on the first Friday of each month"
DEPLOY_KEY = "The deploy key for the staging cluster is rotated every 30 days"


@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "data"


class TestADamagedDirectory:
    def test_the_records_without_a_vector_are_counted(self, data_dir: Path) -> None:
        damage(data_dir)
        store = open_store(data_dir)

        assert store.unreadable_vectors() == 20  # ten memories and their summaries

    def test_nothing_searches_or_changes_the_index(self, data_dir: Path) -> None:
        texts = damage(data_dir)
        store = open_store(data_dir)
        some_id = store.get_all_content()[0]["id"]

        for attempt in (
            lambda: store.recall(texts[0]),
            lambda: store.store(COFFEE),
            lambda: store.forget(some_id),
            lambda: store.forget_batch([some_id]),
            lambda: store.scan_credentials(fix=True),
        ):
            with pytest.raises(DamagedIndexError, match="run `myelin reindex`"):
                attempt()

        assert store.count() == 24

    def test_what_is_stored_can_still_be_read(self, data_dir: Path) -> None:
        """An export and a look for credentials need the text, not the index."""
        texts = damage(data_dir)
        store = open_store(data_dir)

        assert store.count() == 24
        assert sorted(m["content"] for m in store.get_all_content()) == sorted(texts)
        assert len(store.get_all_metadata()) == 24
        assert store.scan_credentials() == []

    def test_a_reindex_makes_it_whole(self, data_dir: Path) -> None:
        texts = damage(data_dir)
        store = open_store(data_dir)
        assert store.unreadable_vectors() == 20

        store.reindex()

        assert store.unreadable_vectors() == 0
        assert store.recall(texts[20])[0].memory.content == texts[20]
        assert store.store(COFFEE) is not None

    def test_a_process_that_found_the_damage_notices_the_repair(
        self, data_dir: Path
    ) -> None:
        texts = damage(data_dir)
        peer = Peer(data_dir)
        try:
            assert "run `myelin reindex`" in peer.refusal("recall", query=texts[20])
            mine = open_store(data_dir)

            mine.reindex()

            assert peer.ask("recall", query=texts[20])["found"][0] == texts[20]
        finally:
            peer.close()


class TestAHealthyDirectory:
    def test_no_vector_is_missing(self, data_dir: Path) -> None:
        store = open_store(data_dir)
        store.store(COFFEE)
        store.store(DEPLOY_KEY)

        assert store.unreadable_vectors() == 0

    def test_the_vectors_are_read_back_once_per_process(
        self, data_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reading every vector back takes a second per 20,000 records."""
        checked: list[str] = []
        count = hippocampus_module.unreadable

        def count_and_note(collection: object) -> int:
            checked.append(getattr(collection, "name", ""))
            return count(collection)

        monkeypatch.setattr(hippocampus_module, "unreadable", count_and_note)
        monkeypatch.setattr(perirhinal_module, "unreadable", count_and_note)
        store = open_store(data_dir)

        memory = store.store(COFFEE)
        assert memory is not None
        store.store(DEPLOY_KEY)
        store.recall("coffee machine")
        store.unreadable_vectors()
        store.forget(memory.id)
        store.recall("deploy key")

        assert checked == ["memories", "summaries"]

    def test_a_store_without_a_directory_is_not_checked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def never(_collection: object) -> int:
            raise AssertionError("no other process can have damaged it")

        monkeypatch.setattr(hippocampus_module, "unreadable", never)
        store = Hippocampus(ephemeral=True, embedder=WordHashEmbedder())

        store.store(COFFEE)

        assert store.recall("coffee machine")[0].memory.content == COFFEE
        assert store.unreadable_vectors() == 0
