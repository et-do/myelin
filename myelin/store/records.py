"""A memory as the records ChromaDB keeps of it.

A memory is stored as one record per chunk.  A record's metadata carries the
memory's dates and counters, the fields of its :class:`MemoryMetadata`, the
day it belongs to and what its text is about (the entorhinal coordinates).
A summary of the whole memory hangs on its parent id.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ..models import Memory, MemoryMetadata
from ..recall.time_cells import memory_day
from .entorhinal import assign_region, extract_keywords, extract_speakers


@dataclass(frozen=True)
class EmbeddedMemory:
    """A memory whose chunks, summary and vectors were worked out beforehand.

    For loading many memories at once when the embedding has been done
    elsewhere, as the benchmarks do with vectors they keep in a cache.
    """

    segments: Sequence[str]
    embeddings: Sequence[Sequence[float]]
    metadata: MemoryMetadata
    summary: str = ""
    summary_embedding: Sequence[float] | None = None
    # For a memory of several chunks, the summary of each chunk and its vector,
    # in the order of the segments; "" for a chunk that has none.
    segment_summaries: Sequence[str] = ()
    segment_summary_embeddings: Sequence[Sequence[float]] = ()


def summaries_of(
    item: EmbeddedMemory, parent_id: str | None, chunk_ids: Sequence[str]
) -> list[tuple[str, str, Sequence[float]]]:
    """The summaries ``store`` writes for *item*: (what it is of, text, vector).

    One of the memory as a whole and, when it has several chunks, one of each
    chunk.  *parent_id* is None for a memory of one chunk.
    """
    found: list[tuple[str, str, Sequence[float]]] = []
    if item.summary and item.summary_embedding is not None:
        found.append((parent_id or chunk_ids[-1], item.summary, item.summary_embedding))
    if parent_id:
        of_chunks = zip(
            chunk_ids, item.segment_summaries, item.segment_summary_embeddings
        )
        found.extend(
            (chunk_id, text, vector) for chunk_id, text, vector in of_chunks if text
        )
    return found


def memory_of(record_id: str, content: str, chroma_meta: dict[str, Any]) -> Memory:
    """The Memory of one stored chunk."""
    return Memory(
        id=record_id,
        content=content,
        metadata=MemoryMetadata.from_chroma(chroma_meta),
        access_count=int(chroma_meta.get("access_count") or 0),
        created_at=datetime.fromisoformat(str(chroma_meta["created_at"])),
        last_accessed=datetime.fromisoformat(str(chroma_meta["last_accessed"])),
    )


def chroma_metadata(memory: Memory, tags: list[str]) -> dict[str, str | int | float]:
    """The metadata one chunk is stored with.

    *tags* are those of the whole memory: a date among them decides the day
    the chunk belongs to (``session_date``, an ordinal the time cells filter
    on); without one it is the day the memory was created.
    """
    meta: dict[str, str | int | float] = {
        "created_at": memory.created_at.isoformat(),
        "last_accessed": memory.last_accessed.isoformat(),
        "access_count": memory.access_count,
    }
    meta.update(memory.metadata.to_chroma())
    attach_context(meta, memory.content)
    created_at = datetime.fromisoformat(str(meta["created_at"]))
    meta["session_date"] = memory_day(tags, created_at).toordinal()
    return meta


def attach_context(chroma_meta: dict[str, str | int | float], text: str) -> None:
    """Set the entorhinal coordinates of *text* on a chunk's metadata.

    ``ec_topics`` (what it is about), ``ec_region`` (the domain) and
    ``ec_speakers`` (who said it).  Only what is found is set.
    """
    ec_topics = extract_keywords(text, top_n=5)
    if ec_topics:
        chroma_meta["ec_topics"] = ",".join(ec_topics)
    ec_region = assign_region(text)
    if ec_region:
        chroma_meta["ec_region"] = ec_region
    speakers = extract_speakers(text)
    if speakers:
        chroma_meta["ec_speakers"] = ",".join(speakers)


def records_of(collection: Any, *, vectors: bool = False) -> list[dict[str, Any]]:
    """Every record of *collection*, ordered by id.

    Each is ``id``, ``content``, ``metadata`` and, with *vectors*, ``vector``.
    """
    include = ["documents", "metadatas"] + (["embeddings"] if vectors else [])
    got = collection.get(include=include)
    records = []
    for position, record_id in enumerate(got["ids"]):
        record = {
            "id": record_id,
            "content": got["documents"][position],
            "metadata": got["metadatas"][position],
        }
        if vectors:
            record["vector"] = [float(x) for x in got["embeddings"][position]]
        records.append(record)
    return sorted(records, key=lambda record: str(record["id"]))
