"""Building a collection's vector index anew from the text it stores.

ChromaDB keeps each record twice: its text and metadata in a database, its
vector in an index beside it.  The index can stop matching the database:

- Releases before 0.7.0 let every process on a data directory save its own
  copy of the index over the files (see :mod:`myelin.lock`).  A copy that
  lacked another process's memories left those without a vector, and ChromaDB
  then answers a search with an error or takes the process down with it.
- A different embedding model makes every stored vector meaningless.

Either way the text is all there, so the vectors can be computed again.  A
collection is rebuilt beside the old one and swapped in by renaming at the
end, which leaves the old one in place if the run is interrupted.  The ids,
the text and the metadata are copied as they are, so everything that refers
to a memory by its id (pins, co-access links, the entity graph) still does.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any
from uuid import UUID

from chromadb.errors import InternalError

# The new collection while it is being filled, and the old one for the moment
# between the two renames that swap them.
BUILDING = ".reindexing"
REPLACED = ".replaced"

_BATCH = 256
_CHECK_BATCH = 1000


def unreadable(collection: Any) -> int:
    """How many records of *collection* have no vector that can be read back.

    Reading a vector by id is what tells: ChromaDB counts and lists records
    from its database, so a record without a vector looks like any other
    until something asks the index for it.  It takes about a second per
    20,000 records.
    """
    ids = collection.get(include=[])["ids"]
    return sum(
        _unreadable_among(collection, ids[start : start + _CHECK_BATCH])
        for start in range(0, len(ids), _CHECK_BATCH)
    )


def _unreadable_among(collection: Any, ids: list[str]) -> int:
    try:
        collection.get(ids=ids, include=["embeddings"])
        return 0
    except InternalError:  # "Error finding id", "Error getting embedding"
        if len(ids) == 1:
            return 1
        half = len(ids) // 2
        return _unreadable_among(collection, ids[:half]) + _unreadable_among(
            collection, ids[half:]
        )


def rebuild(
    client: Any,
    name: str,
    embedder: Any,
    *,
    metadata: dict[str, Any] | None = None,
    on_batch: Callable[[int], None] | None = None,
) -> int:
    """Embed every record of collection *name* again and replace the collection.

    Returns the number of records.  *metadata* is merged into the collection's
    own; *on_batch* is called with the size of each batch that was written.
    The caller makes sure nothing else uses the collection meanwhile.
    """
    old = client.get_collection(name)
    building = name + BUILDING
    merged = {**(old.metadata or {}), **(metadata or {})}
    # ChromaDB keeps the index settings in the configuration and refuses the
    # same settings spelled as "hnsw:" metadata next to it.
    kept = {k: v for k, v in merged.items() if not k.startswith("hnsw:")}
    hnsw = {
        k: v
        for k, v in ((old.configuration or {}).get("hnsw") or {}).items()
        if v is not None
    }
    new = client.create_collection(
        building,
        metadata=kept or None,
        configuration={"hnsw": hnsw or {"space": "cosine"}},
    )
    try:
        total = int(old.count())
        for offset in range(0, total, _BATCH):
            page = old.get(
                limit=_BATCH, offset=offset, include=["documents", "metadatas"]
            )
            documents = [text or "" for text in page["documents"]]
            new.add(
                ids=page["ids"],
                documents=documents,
                metadatas=page["metadatas"],
                embeddings=embedder.encode(documents).tolist(),
            )
            if on_batch is not None:
                on_batch(len(documents))
        if int(new.count()) != total:
            raise RuntimeError(
                f"Rebuilding {name!r} copied {new.count()} of {total} records; "
                f"the collection was left as it was."
            )
    except BaseException:
        client.delete_collection(building)
        raise
    old.modify(name=name + REPLACED)
    new.modify(name=name)
    client.delete_collection(name + REPLACED)
    return total


def finish_interrupted(client: Any, names: Iterable[str]) -> None:
    """Tidy up after a rebuild that was stopped half way.

    Stopped while filling the new collection: the old one is still in place
    and the partial one is dropped.  Stopped between the two renames: the new
    one was complete by then and is put in place.
    """
    existing = {collection.name for collection in client.list_collections()}
    for name in names:
        building, replaced = name + BUILDING, name + REPLACED
        if name not in existing and replaced in existing:
            source = building if building in existing else replaced
            client.get_collection(source).modify(name=name)
            existing.discard(source)
        for leftover in (building, replaced):
            if leftover in existing:
                client.delete_collection(leftover)


def index_directories(chroma_dir: Path) -> set[Path]:
    """The directories ChromaDB keeps its indexes in, one per collection.

    ChromaDB leaves a collection's directory behind when the collection is
    deleted, so a rebuild removes the old ones itself.
    """
    found = set()
    for entry in chroma_dir.iterdir():
        try:
            UUID(entry.name)
        except ValueError:
            continue
        if entry.is_dir():
            found.add(entry)
    return found
