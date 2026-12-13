"""The ChromaDB side of a store: its two collections, kept usable.

A store keeps its memories in one ChromaDB collection and their summaries in
another.  This module opens them, lets the processes on a data directory take
turns on them, reloads ChromaDB's copy of the vector index when another
process changed it, tells when the index lacks vectors, and rebuilds it.

What is written to the collections and how they are searched is not decided
here: see :mod:`myelin.store.hippocampus`.
"""

from __future__ import annotations

import logging
import shutil
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import chromadb

from ..config import MyelinSettings
from ..errors import DamagedIndexError
from ..lock import DataDirLock
from .index_cache import make_room
from .migrations import migrate, stored_version
from .perirhinal import SummaryIndex
from .reindex import finish_interrupted, index_directories, rebuild, unreadable

logger = logging.getLogger(__name__)

# How long an operation waits for another process to finish its turn.
_TURN_WAIT_SECONDS = 60.0


@dataclass
class _IndexCopy:
    """ChromaDB's copy of one directory's vector index in this process.

    ChromaDB keeps one per directory, shared by every client the process has
    on it, and loads it from disk again only once all of them are closed.
    """

    clients: int = 0  # stores of this process that have the directory open
    generation: str = ""  # the mark on the directory (myelin.lock) it matches
    unreadable: int | None = None  # records without a vector; None: not counted


_index_copies: dict[str, _IndexCopy] = {}
_index_copies_lock = threading.Lock()


class ChromaStore:
    """The memories and summaries collections of one store.

    On a data directory (the usual case) other processes may have the same
    collections open, and every use of them goes through :meth:`turn`.  With
    *ephemeral* or a *client* of the caller's the collections live in memory,
    belong to this object alone, and a turn costs nothing.
    """

    def __init__(
        self,
        cfg: MyelinSettings,
        embedder: Any,
        *,
        client: Any | None = None,
        ephemeral: bool = False,
    ) -> None:
        make_room()  # before ChromaDB opens anything: see index_cache.py
        self._settings = cfg
        self._embedder = embedder
        # Re-entrant, so an operation may call another one of the same store.
        self._lock = threading.RLock()
        # Set when other processes may work on the same directory; they and
        # this store then take turns (see turn and myelin.lock).
        self._shared: DataDirLock | None = None
        self._index = _IndexCopy()
        self._turn_depth = 0
        self._turn_advanced = False
        self._client: Any = None
        self._memories: Any = None
        self._summaries: SummaryIndex
        if client is not None or ephemeral:
            # An in-memory client shares its state between instances, so each
            # store gets collections of its own.
            self._client = client or chromadb.EphemeralClient()
            self._memories_name = f"memories_{uuid4().hex[:12]}"
            self._summaries_name = self._memories_name.replace("memories", "summaries")
            self._open_collections()
            migrate(self._memories)
        else:
            cfg.ensure_dirs()
            self._memories_name = "memories"
            self._summaries_name = "summaries"
            self._chroma_path = str(cfg.data_dir / "chroma")
            with _index_copies_lock:
                self._index = _index_copies.setdefault(self._chroma_path, _IndexCopy())
            self._shared = DataDirLock(cfg.data_dir)
            try:
                # Migrations change metadata only, so the others' copies of
                # the vector index stay valid.
                with self.turn():
                    migrate(self._memories)
            except BaseException:
                self.close()
                raise

    # ------------------------------------------------------------------
    # The collections
    # ------------------------------------------------------------------

    @property
    def memories(self) -> Any:
        """The memories collection, as ChromaDB has it open now.

        Ask for it inside a turn and do not keep it: a reload replaces it.
        """
        return self._memories

    @property
    def summaries(self) -> SummaryIndex:
        """The summaries of the memories (see :attr:`memories` on keeping it)."""
        return self._summaries

    @property
    def schema_version(self) -> int:
        """Schema version of the data on disk (see ``store.migrations``)."""
        return stored_version(self._memories)

    def _open_collections(self) -> None:
        names = (self._memories_name, self._summaries_name)
        if self._shared is not None:
            # A reindex of an earlier process may have been stopped half way.
            finish_interrupted(self._client, names)
        self._memories = self._client.get_or_create_collection(
            name=self._memories_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": self._settings.embedding_model,
            },
        )
        # Perirhinal cortex — gist summaries for two-stage recall
        self._summaries = SummaryIndex(
            self._client,
            self._embedder,
            collection_name=self._summaries_name,
        )

    # ------------------------------------------------------------------
    # Turns between processes
    # ------------------------------------------------------------------

    @contextmanager
    def turn(
        self,
        *,
        searches: bool = False,
        changes_vectors: bool = False,
        rebuilds_index: bool = False,
    ) -> Iterator[None]:
        """Run one operation on ChromaDB while no other process does.

        ChromaDB keeps the vector index in memory and never notices what
        another process adds (see :mod:`myelin.lock`).  Every operation
        therefore holds the directory's lock, and starts by reloading the
        index if another process has changed vectors since this one last
        looked.  An operation that adds, replaces or removes vectors says so
        with *changes_vectors*, which tells the other processes to reload.

        Changing metadata alone (access counts, migrations) is not announced:
        ChromaDB reads metadata from its database each time.  It still needs
        the turn, because any write can make ChromaDB save this process's
        copy of the index, and that copy has to be complete.

        The copy belongs to the process, not to this store (see
        :class:`_IndexCopy`): a second store on the directory in the same
        process shares it, and sees this one's changes without reloading.

        An operation that queries the index says so with *searches*.  It and
        every operation that changes vectors is refused when the index lacks
        vectors for stored records (see :meth:`unreadable_vectors`): ChromaDB
        can take the process down on such an index.  Only :meth:`reindex`,
        which repairs it, passes *rebuilds_index* instead.
        """
        with self._lock:
            shared = self._shared
            if shared is None:  # in-memory: no other process can see it
                yield
                return
            outermost = self._turn_depth == 0
            if outermost:
                shared.acquire(_TURN_WAIT_SECONDS)
            self._turn_depth += 1
            try:
                if outermost:
                    self._catch_up(shared)
                if searches or changes_vectors:
                    self._require_whole_index()
                if (changes_vectors or rebuilds_index) and not self._turn_advanced:
                    self._index.generation = shared.advance()
                    self._turn_advanced = True
                yield
            finally:
                self._turn_depth -= 1
                if outermost:
                    self._turn_advanced = False
                    shared.release()

    def _catch_up(self, shared: DataDirLock) -> None:
        """Make ChromaDB's copy of the index the one that is on disk."""
        index = self._index
        if index.clients and shared.generation() != index.generation:
            others = index.clients - (self._client is not None)
            if others:
                raise RuntimeError(
                    f"Another process changed the memories in "
                    f"{self._settings.data_dir}, and ChromaDB only loads them "
                    f"again once every store this process has on the directory "
                    f"is closed: {others} other(s) are open.  Use one store "
                    f"(one MemoryEngine) per data directory in a process."
                )
            logger.info("another process changed the memories; reloading the index")
            self._release_client()
            if index.unreadable:  # it may have been a reindex
                index.unreadable = None
        if self._client is None:
            self._open_client(shared)

    def _open_client(self, shared: DataDirLock) -> None:
        index = self._index
        self._client = chromadb.PersistentClient(path=self._chroma_path)
        with _index_copies_lock:
            if index.clients == 0:  # no copy yet: ChromaDB loads one from now on
                index.generation = shared.generation()
            index.clients += 1
        self._open_collections()

    def _release_client(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            try:
                client.close()
            finally:
                with _index_copies_lock:
                    self._index.clients -= 1

    def close(self) -> None:
        """Give up ChromaDB's files and memory.

        On a data directory a later operation opens them again.  A store in
        memory ends here: its collections are deleted, because ChromaDB keeps
        every collection of a process until then and each one slows down the
        stores that come after it.
        """
        with self._lock:
            if self._shared is not None:
                self._release_client()
                if self._index.clients == 0:
                    # The next store loads the index from disk and looks at
                    # it with fresh eyes.
                    self._index.unreadable = None
            elif self._memories is not None:
                for name in (self._memories_name, self._summaries_name):
                    self._client.delete_collection(name)
                self._memories = None

    # ------------------------------------------------------------------
    # An index that lacks vectors
    # ------------------------------------------------------------------

    def unreadable_vectors(self) -> int:
        """How many memories and summaries have no vector in the index.

        Such a record is stored but cannot be found, and a search of an index
        that lacks vectors can fail or take the process down.  Releases
        before 0.7.0 could leave a directory like that (see
        :mod:`myelin.store.reindex`); :meth:`reindex` repairs it.

        Counted once per process, and again after another process changed an
        index that was found damaged.
        """
        with self.turn():
            return self._unreadable()

    def _unreadable(self) -> int:
        if self._shared is None:  # in-memory: no other process ever wrote it
            return 0
        index = self._index
        if index.unreadable is None:
            index.unreadable = unreadable(self._memories) + self._summaries.unreadable()
            if index.unreadable:
                logger.warning(
                    "%d records in %s have no vector; run `myelin reindex`",
                    index.unreadable,
                    self._settings.data_dir,
                )
        return index.unreadable

    def _require_whole_index(self) -> None:
        """Keep searches and changes away from an index that lacks vectors."""
        missing = self._unreadable()
        if missing:
            raise DamagedIndexError(
                f"{missing} memories or summaries in {self._settings.data_dir} "
                f"have no vector in the index: they cannot be found, and a "
                f"search can fail.  A release before 0.7.0 let processes that "
                f"shared the directory overwrite each other's index.  The text "
                f"is all still stored: run `myelin reindex` to rebuild the index."
            )

    def reindex(
        self, progress: Callable[[int, int], None] | None = None
    ) -> dict[str, int]:
        """Embed every memory and summary again and build the vector index anew.

        For a directory whose index no longer matches what is stored (see
        :mod:`myelin.store.reindex`) and after a change of embedding model.
        Text, metadata and ids stay as they are.  Other processes on the
        directory wait until it is done and then load the new index.

        *progress* is called with the number of records done and the total.
        Returns how many ``memories`` and ``summaries`` were embedded.
        """
        with self.turn(rebuilds_index=True):
            names = (self._memories_name, self._summaries_name)
            # ChromaDB does not remove the index files of a collection that
            # is deleted.  When the directory holds nothing but these two
            # collections, every index directory in it is about to be one.
            replaced: set[Path] = set()
            if self._shared is not None:
                found = {c.name for c in self._client.list_collections()}
                if found <= set(names):
                    replaced = index_directories(Path(self._chroma_path))
            total = sum(int(self._client.get_collection(n).count()) for n in names)
            done = 0

            def on_batch(size: int) -> None:
                nonlocal done
                done += size
                if progress is not None:
                    progress(done, total)

            memories = rebuild(
                self._client,
                self._memories_name,
                self._embedder,
                metadata={"embedding_model": self._settings.embedding_model},
                on_batch=on_batch,
            )
            summaries = rebuild(
                self._client, self._summaries_name, self._embedder, on_batch=on_batch
            )
            self._index.unreadable = 0
            if self._shared is None:
                self._open_collections()
            else:
                # ChromaDB keeps the files of the old index open until its
                # client is closed, and Windows does not delete open files.
                self._release_client()
                for directory in replaced:
                    shutil.rmtree(directory, ignore_errors=True)
                self._open_client(self._shared)
        return {"memories": memories, "summaries": summaries}
