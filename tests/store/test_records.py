"""The store's public ways to write and read a memory's records.

Benchmarks and tests used to reach into the ChromaDB collections for these.
"""

from __future__ import annotations

from myelin.models import MemoryMetadata
from myelin.store.hippocampus import Hippocampus
from tests.store.peer_process import WordHashEmbedder

COFFEE = "The office coffee machine is descaled on the first Friday of each month"
RUNBOOK = " ".join(
    f"Step {n} of the failover runbook moves replica {n} to the standby region."
    for n in range(60)
)


def _store() -> Hippocampus:
    return Hippocampus(ephemeral=True, embedder=WordHashEmbedder())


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
