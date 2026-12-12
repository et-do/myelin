"""The store's public ways to write and read a memory's records.

Benchmarks and tests used to reach into the ChromaDB collections for these.
"""

from __future__ import annotations

from typing import Any

from myelin.models import MemoryMetadata
from myelin.store.chunking import chunk
from myelin.store.hippocampus import Hippocampus
from myelin.store.perirhinal import summarise
from myelin.store.prefrontal import classify_memory_type
from myelin.store.records import EmbeddedMemory
from tests.store.peer_process import WordHashEmbedder

COFFEE = "The office coffee machine is descaled on the first Friday of each month"
RUNBOOK = " ".join(
    f"Step {n} of the failover runbook moves replica {n} to the standby region."
    for n in range(60)
)


def _store() -> Hippocampus:
    return Hippocampus(ephemeral=True, embedder=WordHashEmbedder())


def _prepared(text: str, **metadata: Any) -> EmbeddedMemory:
    """*text* chunked, summarised and embedded the way ``store`` does it."""
    embedder = WordHashEmbedder()
    segments = chunk(text, max_chars=1000, overlap_chars=200)
    summary = summarise(text)
    of_segments = [summarise(segment) or "" for segment in segments]
    return EmbeddedMemory(
        segments=segments,
        embeddings=[embedder.encode(segment).tolist() for segment in segments],
        metadata=MemoryMetadata(**metadata, memory_type=classify_memory_type(text)),
        summary=summary or "",
        summary_embedding=embedder.encode(summary).tolist() if summary else None,
        segment_summaries=of_segments,
        segment_summary_embeddings=[embedder.encode(s).tolist() for s in of_segments],
    )


def _without_identity(record: dict[str, Any]) -> dict[str, Any]:
    """A record minus what differs between any two stores of the same text."""
    metadata = {
        key: value
        for key, value in record["metadata"].items()
        if key not in {"created_at", "last_accessed", "parent_id"}
    }
    return {**record, "id": "", "metadata": metadata}


class TestLoadEmbedded:
    def test_a_short_memory_gets_the_records_store_writes(self) -> None:
        stored, loaded = _store(), _store()
        stored.store(COFFEE, MemoryMetadata(project="office", tags=["2026/11/06"]))

        written = loaded.load_embedded(
            [_prepared(COFFEE, project="office", tags=["2026/11/06"])]
        )

        assert written == 1
        ours, theirs = loaded.dump(vectors=True), stored.dump(vectors=True)
        assert [_without_identity(r) for r in ours["memories"]] == [
            _without_identity(r) for r in theirs["memories"]
        ]
        (memory,), (summary,) = ours["memories"], ours["summaries"]
        assert memory["metadata"]["parent_id"] == memory["id"]
        assert summary["id"] == f"summary_{memory['id']}"
        assert summary["content"] == theirs["summaries"][0]["content"]
        assert summary["vector"] == theirs["summaries"][0]["vector"]

    def test_the_chunks_of_a_long_memory_get_the_records_store_writes(self) -> None:
        stored, loaded = _store(), _store()
        stored.store(RUNBOOK, MemoryMetadata(scope="ops"))

        written = loaded.load_embedded([_prepared(RUNBOOK, scope="ops")])

        ours, theirs = loaded.dump(vectors=True), stored.dump(vectors=True)
        assert written == len(ours["memories"]) > 1
        by_text = lambda record: record["content"]  # noqa: E731
        assert sorted(map(_without_identity, ours["memories"]), key=by_text) == (
            sorted(map(_without_identity, theirs["memories"]), key=by_text)
        )
        parents = {record["metadata"]["parent_id"] for record in ours["memories"]}
        assert len(parents) == 1
        assert not parents & {record["id"] for record in ours["memories"]}
        # store() writes a summary for the memory and one for each chunk.
        chunk_ids = {record["id"] for record in ours["memories"]}
        assert {s["metadata"]["parent_id"] for s in ours["summaries"]} == (
            parents | chunk_ids
        )
        text_and_vector = lambda s: (s["content"], s["vector"])  # noqa: E731
        assert sorted(map(text_and_vector, ours["summaries"])) == (
            sorted(map(text_and_vector, theirs["summaries"]))
        )

    def test_what_was_loaded_is_recalled(self) -> None:
        store = _store()

        store.load_embedded([_prepared(COFFEE), _prepared(RUNBOOK, scope="ops")])

        found = store.recall("when is the coffee machine descaled")
        assert found[0].memory.content == COFFEE
        assert "failover runbook" in store.recall("failover runbook")[0].memory.content

    def test_it_looks_for_no_duplicate_and_embeds_nothing(self) -> None:
        class NeverAsked(WordHashEmbedder):
            def encode(self, sentences: Any, **kwargs: Any) -> Any:
                raise AssertionError("the vectors were given")

        store = Hippocampus(ephemeral=True, embedder=NeverAsked())

        store.load_embedded([_prepared(COFFEE), _prepared(COFFEE)])

        assert store.count() == 2


class TestUpdateMetadata:
    def test_only_the_named_fields_change(self) -> None:
        store = _store()
        memory = store.store(COFFEE, MemoryMetadata(project="office"))
        assert memory is not None
        (before,) = store.dump()["memories"]

        store.update_metadata(memory.id, {"access_count": 7, "project": "kitchen"})

        (after,) = store.dump()["memories"]
        assert after["metadata"] == {
            **before["metadata"],
            "access_count": 7,
            "project": "kitchen",
        }
        assert after["content"] == COFFEE


class TestDump:
    def test_lists_what_is_stored_in_id_order(self) -> None:
        store = _store()
        for n in range(4):
            store.store(f"Server rack {n} is cooled by unit {n * 7} on floor {n + 2}")

        dump = store.dump()

        assert set(dump) == {"memories", "summaries"}
        assert len(dump["memories"]) == len(dump["summaries"]) == 4
        assert [m["id"] for m in dump["memories"]] == sorted(
            m["id"] for m in dump["memories"]
        )
        assert set(dump["memories"][0]) == {"id", "content", "metadata"}

    def test_vectors_come_only_when_asked_for(self) -> None:
        store = _store()
        store.store(COFFEE)

        (memory,) = store.dump(vectors=True)["memories"]

        assert memory["vector"] == WordHashEmbedder().encode(COFFEE).tolist()
