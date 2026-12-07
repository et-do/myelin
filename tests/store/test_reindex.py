"""Rebuilding the vector index from the stored text (``myelin reindex``)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import chromadb
import pytest
from chromadb.api.models.Collection import Collection

from myelin.config import MyelinSettings
from myelin.store import hippocampus as hippocampus_module
from myelin.store.hippocampus import Hippocampus
from tests.store.damaged_directory import damage
from tests.store.peer_process import (
    WordHashEmbedder,
    open_store,
    unreadable_vectors,
)
from tests.store.test_shared_directory import Peer

COFFEE = "The office coffee machine is descaled on the first Friday of each month"
DEPLOY_KEY = "The deploy key for the staging cluster is rotated every 30 days"


@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "data"


def _records(collection: Any) -> list[tuple[str, str, dict[str, Any]]]:
    got = collection.get(include=["documents", "metadatas"])
    return sorted(zip(got["ids"], got["documents"], got["metadatas"]))


def _collections(data_dir: Path) -> list[str]:
    client = chromadb.PersistentClient(path=str(data_dir / "chroma"))
    try:
        return sorted(collection.name for collection in client.list_collections())
    finally:
        client.close()


def _index_directories(data_dir: Path) -> set[str]:
    return {entry.name for entry in (data_dir / "chroma").iterdir() if entry.is_dir()}


class TestADamagedDirectory:
    def test_every_memory_is_found_again(self, data_dir: Path) -> None:
        texts = damage(data_dir)
        store = open_store(data_dir)
        assert unreadable_vectors(store) == 10  # the damage is real

        report = store.reindex()

        assert report == {"memories": 24, "summaries": 24}
        assert unreadable_vectors(store) == 0
        for text in texts:
            assert store.recall(text)[0].memory.content == text

    def test_ids_text_and_metadata_stay_as_they_are(self, data_dir: Path) -> None:
        damage(data_dir)
        store = open_store(data_dir)
        memories = _records(store._collection)
        summaries = _records(store._summaries._collection)
        version = store.schema_version

        store.reindex()

        assert _records(store._collection) == memories
        assert _records(store._summaries._collection) == summaries
        assert store.schema_version == version
        assert _collections(data_dir) == ["memories", "summaries"]

    def test_a_process_started_later_finds_everything(self, data_dir: Path) -> None:
        texts = damage(data_dir)
        store = open_store(data_dir)
        store.reindex()
        store.close()

        peer = Peer(data_dir)
        try:
            for text in texts:
                assert peer.ask("recall", query=text)["found"][0] == text
            assert peer.ask("unreadable")["unreadable"] == 0
        finally:
            peer.close()

    def test_a_process_that_had_it_open_loads_the_new_index(
        self, data_dir: Path
    ) -> None:
        texts = damage(data_dir)
        peer = Peer(data_dir)
        try:
            assert peer.ask("count")["count"] == 24
            store = open_store(data_dir)

            store.reindex()

            for text in texts:
                assert peer.ask("recall", query=text)["found"][0] == text
        finally:
            peer.close()

    def test_the_old_index_files_are_removed(self, data_dir: Path) -> None:
        """ChromaDB leaves them behind when a collection is deleted."""
        texts = damage(data_dir)
        old = _index_directories(data_dir)
        assert len(old) == 2
        store = open_store(data_dir)

        store.reindex()

        assert not old & _index_directories(data_dir)
        assert store.recall(texts[20])[0].memory.content == texts[20]

    def test_they_are_removed_after_chromadb_has_let_go_of_them(
        self, data_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ChromaDB keeps the old index files open until its client is closed,
        and Windows does not delete a file that is open."""
        damage(data_dir)
        store = open_store(data_dir)
        client_was_open: list[bool] = []
        remove = shutil.rmtree

        def note_and_remove(path: Any, **kwargs: Any) -> None:
            client_was_open.append(store._client is not None)
            remove(path, **kwargs)

        monkeypatch.setattr(hippocampus_module.shutil, "rmtree", note_and_remove)

        store.reindex()

        assert client_was_open == [False, False]

    def test_progress_counts_memories_and_summaries(self, data_dir: Path) -> None:
        damage(data_dir)
        store = open_store(data_dir)
        seen: list[tuple[int, int]] = []

        store.reindex(lambda done, total: seen.append((done, total)))

        assert seen[-1] == (48, 48)
        assert [done for done, _ in seen] == sorted({done for done, _ in seen})


class TestAnotherEmbeddingModel:
    def test_the_vectors_come_from_the_model_in_use_now(self, data_dir: Path) -> None:
        store = open_store(data_dir)
        store.store(COFFEE)
        store.store(DEPLOY_KEY)
        store.close()
        cfg = MyelinSettings(data_dir=data_dir, embedding_model="another-model")
        other = Hippocampus(cfg=cfg, embedder=WordHashEmbedder(dimensions=96))

        other.reindex()

        assert other.recall("when is the coffee machine descaled")[
            0
        ].memory.content == (COFFEE)
        stored = other._collection.get(include=["embeddings"])
        assert {len(vector) for vector in stored["embeddings"]} == {96}
        assert other._collection.metadata["embedding_model"] == "another-model"


class TestInterrupted:
    """The old collection stays in place until the new one is complete."""

    @staticmethod
    def _two_memories(data_dir: Path) -> None:
        store = open_store(data_dir)
        store.store(COFFEE)
        store.store(DEPLOY_KEY)
        store.close()

    @staticmethod
    def _assert_intact(data_dir: Path) -> None:
        """The next process to open the directory finds it whole and tidy."""
        store = open_store(data_dir)
        assert store.count() == 2
        assert store.recall("deploy key rotated")[0].memory.content == DEPLOY_KEY
        assert store.check_integrity()["consistent"]
        store.close()
        assert _collections(data_dir) == ["memories", "summaries"]

    def test_stopped_while_embedding(self, data_dir: Path) -> None:
        self._two_memories(data_dir)

        class Unplugged(WordHashEmbedder):
            def encode(self, sentences: Any, **kwargs: Any) -> Any:
                raise KeyboardInterrupt

        store = Hippocampus(cfg=MyelinSettings(data_dir=data_dir), embedder=Unplugged())
        with pytest.raises(KeyboardInterrupt):
            store.reindex()
        store.close()

        assert _collections(data_dir) == ["memories", "summaries"]
        self._assert_intact(data_dir)

    def test_killed_while_embedding(self, data_dir: Path) -> None:
        """Nothing got to clean up: the half-filled collection is still there."""
        self._two_memories(data_dir)
        client = chromadb.PersistentClient(path=str(data_dir / "chroma"))
        client.create_collection("memories.reindexing")
        client.close()

        self._assert_intact(data_dir)

    @pytest.mark.parametrize("renames_done", [1, 2])
    def test_stopped_while_swapping_the_collections_in(
        self, data_dir: Path, renames_done: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Between the two renames there is no collection called "memories"."""
        self._two_memories(data_dir)
        store = open_store(data_dir)
        rename = Collection.modify
        renames = 0

        def rename_then_stop(collection: Collection, *args: Any, **kwargs: Any) -> None:
            nonlocal renames
            if renames == renames_done:
                raise KeyboardInterrupt
            renames += 1
            rename(collection, *args, **kwargs)

        with monkeypatch.context() as patched:
            patched.setattr(Collection, "modify", rename_then_stop)
            with pytest.raises(KeyboardInterrupt):
                store.reindex()
        store.close()

        self._assert_intact(data_dir)


class TestInMemory:
    def test_a_store_without_a_directory_can_be_reindexed(self) -> None:
        store = Hippocampus(ephemeral=True, embedder=WordHashEmbedder())
        store.store(COFFEE)
        store.store(DEPLOY_KEY)

        assert store.reindex() == {"memories": 2, "summaries": 2}

        assert store.recall("deploy key rotated")[0].memory.content == DEPLOY_KEY
