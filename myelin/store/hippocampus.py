"""Hippocampus — the episodic memory store.

The core of Myelin: what a memory becomes when it is stored (gate, chunks,
vectors, summary), forgetting, and reading back what is stored.  The
ChromaDB collections underneath are :class:`ChromaStore`'s; finding
memories for a query is :class:`myelin.recall.pipeline.RecallPipeline`'s,
which :meth:`Hippocampus.recall` hands the query to.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from ..config import MyelinSettings, settings
from ..log import suppress_noisy_loggers
from ..models import Memory, MemoryMetadata, RecallResult
from .amygdala import passes_gate
from .chroma import ChromaStore
from .chunking import chunk
from .neocortex import SemanticNetwork
from .perirhinal import summarise
from .prefrontal import classify_memory_type
from .records import (
    EmbeddedMemory,
    attach_context,
    chroma_metadata,
    records_of,
    summaries_of,
)
from .redaction import redact

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

    from ..recall.reranker import Neocortex

suppress_noisy_loggers()

logger = logging.getLogger(__name__)

# ChromaDB limits how many records one call may add.
_LOAD_BATCH = 5000


class _LazyEmbedder:
    """Loads the embedding model the first time something is embedded.

    Importing sentence-transformers pulls in torch, and loading the weights
    takes longer still.  Work that never embeds anything — status, decay,
    forget, export, consolidation — should not pay for either.
    """

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: SentenceTransformer | None = None
        self._lock = threading.Lock()

    def encode(self, sentences: Any, **kwargs: Any) -> Any:
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self._model_name)
        return self._model.encode(sentences, **kwargs)


class Hippocampus:
    """Vector-based episodic memory store backed by ChromaDB."""

    def __init__(
        self,
        cfg: MyelinSettings | None = None,
        embedder: SentenceTransformer | None = None,
        *,
        ephemeral: bool = False,
        client: Any | None = None,
        reranker: Neocortex | None = None,
        semantic_network: SemanticNetwork | None = None,
    ) -> None:
        self._settings = cfg or settings
        self._embedder: Any = embedder or _LazyEmbedder(self._settings.embedding_model)
        # Neocortex — optional cross-encoder for deliberative re-ranking
        self._reranker = reranker
        # The two collections, and the turns other processes and this one
        # take on them: every use of the collections is inside one.
        self._chroma = ChromaStore(
            self._settings, self._embedder, client=client, ephemeral=ephemeral
        )
        # Recall is built on the store, so the store imports it only here.
        from ..recall.pipeline import RecallPipeline

        self._recall = RecallPipeline(
            self._chroma,
            self._settings,
            self._embedder,
            reranker=reranker,
            semantic_network=semantic_network,
        )

    def close(self) -> None:
        """Give up ChromaDB's files and memory.

        A later operation opens them again.
        """
        self._chroma.close()

    @property
    def embedder(self) -> Any:
        """The model that turns text into vectors."""
        return self._embedder

    @property
    def reranker(self) -> Neocortex | None:
        """The cross-encoder that re-ranks candidates, when there is one."""
        return self._reranker

    def warm_up(self) -> None:
        """Pre-warm embedding and reranker models with dummy inference."""
        self._embedder.encode("warmup")
        if self._reranker is not None:
            self._reranker.rerank("warmup", ["warmup"])

    # ------------------------------------------------------------------
    # Store
    # ------------------------------------------------------------------

    def store(
        self,
        content: str,
        metadata: MemoryMetadata | None = None,
        overwrite: bool = False,
    ) -> Memory | None:
        """Embed and store a memory, chunking long content automatically.

        Long content is split into focused segments (pattern separation)
        so each embedding stays within the model's attention window.
        Returns the first chunk's Memory, or None if the gate rejects it.

        When *overwrite* is True and content is a near-duplicate of an
        existing memory, the old memory (all its chunks and gists) is
        deleted before the new content is stored.  The returned Memory
        will have ``replaced_id`` set to the parent_id of the deleted
        memory so callers can surface the replacement to users.

        Duplicates are only looked for in the memory's own namespace
        (``metadata.agent_id``; the shared namespace when unset), so one
        agent can neither block nor overwrite another agent's memory.

        Credentials are blanked out of the content first (see
        :mod:`myelin.store.redaction`), unless ``secret_scan`` is ``"off"``;
        with ``"reject"`` such content is not stored at all.  The returned
        Memory lists what was blanked out in ``redacted``.
        """
        redacted: list[str] = []
        if self._settings.secret_scan != "off":
            content, redacted = redact(content)
            if redacted and self._settings.secret_scan == "reject":
                return None
        with self._chroma.turn(changes_vectors=True):
            memory = self._store_impl(content, metadata, overwrite=overwrite)
        if memory is not None:
            memory.redacted = redacted
        return memory

    def _store_impl(
        self,
        content: str,
        metadata: MemoryMetadata | None = None,
        overwrite: bool = False,
    ) -> Memory | None:
        meta = metadata or MemoryMetadata()

        # Gate check on full content (dedup + length)
        embedding = self._embedder.encode(content).tolist()
        admitted, replaced_id = self._admit(content, embedding, meta, overwrite)
        if not admitted:
            return None

        # PFC schema-consistent encoding: auto-classify if no type provided
        if meta.memory_type is None:
            mt = classify_memory_type(content)
            meta = meta.model_copy(update={"memory_type": mt})

        # Chunk if content exceeds the model's effective window
        segments = chunk(
            content,
            max_chars=self._settings.chunk_max_chars,
            overlap_chars=self._settings.chunk_overlap_chars,
        )
        if len(segments) <= 1:
            memory = self._store_whole(content, embedding, meta)
        else:
            memory = self._store_chunks(content, segments, meta)
        if replaced_id:
            memory.replaced_id = replaced_id
        return memory

    def _admit(
        self,
        content: str,
        embedding: list[float],
        meta: MemoryMetadata,
        overwrite: bool,
    ) -> tuple[bool, str | None]:
        """Whether *content* may be stored, and the memory it replaced for that.

        The gate turns down what is too short or a near-duplicate of a
        memory in the same namespace.  With *overwrite*, a near-duplicate is
        deleted instead and its parent id returned.
        """
        existing_sim: list[float] = []
        nearest_parent_id: str | None = None
        if self._chroma.memories.count() > 0:
            hits = self._chroma.memories.query(
                query_embeddings=[embedding],
                n_results=1,
                where={"agent_id": meta.agent_id or ""},
                include=["distances", "metadatas"],
            )
            if hits["distances"] and hits["distances"][0]:
                existing_sim = [1.0 - d for d in hits["distances"][0]]
            if overwrite and hits["metadatas"] and hits["metadatas"][0]:
                nearest_meta = hits["metadatas"][0][0]
                nearest_parent_id = str(nearest_meta.get("parent_id", "")) or None

        ok, reason = passes_gate(content, existing_sim, cfg=self._settings)
        if ok:
            return True, None
        if overwrite and reason.startswith("near-duplicate") and nearest_parent_id:
            # Remove the stale memory so the replacement can be stored.
            self._delete_memory_by_parent_id(nearest_parent_id)
            return True, nearest_parent_id
        return False, None

    def _store_whole(
        self, content: str, embedding: list[float], meta: MemoryMetadata
    ) -> Memory:
        """Store content that fits the model's window as one record."""
        memory = Memory(content=content, metadata=meta)
        chroma_meta = chroma_metadata(memory, meta.tags)
        # Set parent_id = memory.id so gist-guided recall can
        # filter on parent_id uniformly (single + multi chunk).
        chroma_meta["parent_id"] = memory.id
        self._chroma.memories.add(
            ids=[memory.id],
            embeddings=[embedding],
            documents=[content],
            metadatas=[chroma_meta],
        )
        # Perirhinal gist for single-chunk memories
        try:
            gist = summarise(content)
            if gist:
                self._chroma.summaries.add(memory.id, gist)
        except Exception:
            logger.warning("Gist indexing failed for %s", memory.id, exc_info=True)
        return memory

    def _store_chunks(
        self, content: str, segments: list[str], meta: MemoryMetadata
    ) -> Memory:
        """Store long content as one record per segment under a shared parent id.

        Returns the first segment's Memory.
        """
        parent_id = uuid4().hex

        # Batch-encode all chunks at once (much faster than one-at-a-time)
        seg_embeddings = self._embedder.encode(segments)

        memories: list[Memory] = []
        embeddings: list[list[float]] = []
        metadatas: list[dict[str, Any]] = []
        for seg, seg_emb in zip(segments, seg_embeddings):
            chunk_meta = meta.model_copy(update={"parent_id": parent_id})
            memory = Memory(content=seg, metadata=chunk_meta)
            memories.append(memory)
            embeddings.append(seg_emb.tolist())
            metadatas.append(chroma_metadata(memory, meta.tags))
        ids = [memory.id for memory in memories]

        self._chroma.memories.add(
            ids=ids,
            embeddings=embeddings,
            documents=[memory.content for memory in memories],
            metadatas=metadatas,
        )

        # Perirhinal gist — session-level summary under parent_id.
        # Wrapped in try/except so chunks remain stored even if gist
        # indexing fails (partial data is better than rollback).
        try:
            gist = summarise(content)
            if gist:
                self._chroma.summaries.add(parent_id, gist)

            # Per-chunk gists: each chunk gets its own gist in the summary
            # index.  This gives the perirhinal pathway finer-grained
            # coverage — a specific fact buried in one chunk can be
            # matched even if the session-level gist misses it.
            for chunk_id, seg in zip(ids, segments):
                chunk_gist = summarise(seg)
                if chunk_gist:
                    self._chroma.summaries.add(chunk_id, chunk_gist)
        except Exception:
            logger.warning(
                "Gist indexing failed for parent %s",
                parent_id,
                exc_info=True,
            )
        return memories[0]

    # ------------------------------------------------------------------
    # Recall
    # ------------------------------------------------------------------

    def recall(
        self,
        query: str,
        *,
        n_results: int | None = None,
        project: str | None = None,
        language: str | None = None,
        scope: str | None = None,
        memory_type: str | None = None,
        agent_id: str | None = None,
        auto_filter: bool = True,
        reference_date: datetime | None = None,
    ) -> list[RecallResult]:
        """Retrieve memories by semantic similarity with multi-signal re-ranking.

        *agent_id* selects the namespace: ``"x"`` returns agent x's memories
        plus shared ones, ``""`` returns shared memories only, and ``None``
        searches every namespace (library and maintenance use).

        The stages are those of :meth:`RecallPipeline.recall`.
        """
        return self._recall.recall(
            query,
            n_results=n_results,
            project=project,
            language=language,
            scope=scope,
            memory_type=memory_type,
            agent_id=agent_id,
            auto_filter=auto_filter,
            reference_date=reference_date,
        )

    # ------------------------------------------------------------------
    # Forget
    # ------------------------------------------------------------------

    def _delete_chunks(self, ids: list[str]) -> int:
        """Delete chunks by ID, along with gists that no longer describe anything.

        Caller must hold a turn.  A per-chunk gist goes with its chunk; a
        memory-level gist goes once the last chunk of that memory is gone.
        Returns the number of chunks that existed and were deleted.
        """
        if not ids:
            return 0
        found = self._chroma.memories.get(ids=ids, include=["metadatas"])
        found_ids: list[str] = found["ids"]
        if not found_ids:
            return 0
        parent_ids = {
            str(meta.get("parent_id") or mid)
            for mid, meta in zip(found_ids, found["metadatas"] or [])
        }
        self._chroma.memories.delete(ids=found_ids)
        survivors = self._chroma.memories.get(
            where={"parent_id": {"$in": sorted(parent_ids)}},
            include=["metadatas"],
        )
        surviving_parents = {
            str(meta.get("parent_id")) for meta in survivors["metadatas"] or []
        }
        orphaned = {*found_ids, *(parent_ids - surviving_parents)}
        self._chroma.summaries.delete_many(sorted(orphaned))
        return len(found_ids)

    def _delete_memory_by_parent_id(self, parent_id: str) -> None:
        """Delete every chunk and gist of one stored memory.

        Caller must hold a turn.
        """
        chunks = self._chroma.memories.get(where={"parent_id": parent_id}, include=[])
        self._delete_chunks(chunks["ids"])

    def forget(self, memory_id: str) -> bool:
        """Remove a memory by ID — all of its chunks, not just the one named.

        Returns False when no memory has that ID.
        """
        with self._chroma.turn(changes_vectors=True):
            hit = self._chroma.memories.get(ids=[memory_id], include=["metadatas"])
            if not hit["ids"]:
                return False
            metas = hit["metadatas"] or [{}]
            parent_id = str(metas[0].get("parent_id") or memory_id)
            siblings = self._chroma.memories.get(
                where={"parent_id": parent_id}, include=[]
            )
            self._delete_chunks(list({memory_id, *siblings["ids"]}))
            return True

    def forget_batch(self, memory_ids: list[str]) -> int:
        """Remove individual chunks by ID (decay, eviction). Returns count deleted."""
        with self._chroma.turn(changes_vectors=True):
            return self._delete_chunks(memory_ids)

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def count(self) -> int:
        with self._chroma.turn():
            return int(self._chroma.memories.count())

    @property
    def schema_version(self) -> int:
        """Schema version of the data on disk (see ``store.migrations``)."""
        return self._chroma.schema_version

    def check_integrity(self) -> dict[str, Any]:
        """Verify data consistency between memories and summaries."""
        with self._chroma.turn():
            mem_count = int(self._chroma.memories.count())
            summary_count = self._chroma.summaries.count()
        return {
            "memory_count": mem_count,
            "summary_count": summary_count,
            "consistent": mem_count >= summary_count,
        }

    def get_all_metadata(self) -> list[dict[str, Any]]:
        """Metadata for all memories (used by decay sweep)."""
        with self._chroma.turn():
            result = self._chroma.memories.get(include=["metadatas"])
            _metas = result["metadatas"]
            if _metas is None:
                return []
            return [{"id": id_, **meta} for id_, meta in zip(result["ids"], _metas)]

    def get_all_content(self) -> list[dict[str, str]]:
        """IDs and content for all memories (used by consolidation replay)."""
        with self._chroma.turn():
            result = self._chroma.memories.get(include=["documents"])
            _docs = result["documents"]
            if _docs is None:
                return []
            return [
                {"id": id_, "content": doc}
                for id_, doc in zip(result["ids"], _docs)
                if doc
            ]

    def scan_credentials(self, *, fix: bool = False) -> list[dict[str, Any]]:
        """Stored text that contains credentials; with *fix*, blank it out.

        ``store`` has blanked out credentials only since that check exists;
        this looks at what is already on disk: every memory (each chunk of a
        long one) and every session summary.  Returns one entry per affected
        record: ``id``, ``where`` ("memory" or "summary"), ``project`` and
        the ``kinds`` found.  The credentials themselves are never returned.

        With *fix*, the text is rewritten with ``[REDACTED:<kind>]`` in place
        of each credential, embedded again, and its topic keywords are
        recomputed (they are derived from the text).  Ids, dates, access
        counts and everything keyed by id (pins, co-access links) stay as
        they are.
        """
        with self._chroma.turn(changes_vectors=fix):
            stored = self._chroma.memories.get(include=["documents", "metadatas"])
            findings: list[dict[str, Any]] = []
            ids: list[str] = []
            documents: list[str] = []
            metadatas: list[dict[str, Any]] = []
            for mid, doc, meta in zip(
                stored["ids"], stored["documents"] or [], stored["metadatas"] or []
            ):
                clean, kinds = redact(doc or "")
                if not kinds:
                    continue
                findings.append(
                    {
                        "id": mid,
                        "where": "memory",
                        "project": str(meta.get("project") or ""),
                        "kinds": kinds,
                    }
                )
                if fix:
                    new_meta: dict[str, Any] = dict(meta)
                    # Derived from the text; cleared first because
                    # attach_context only sets what it finds.
                    new_meta.update(ec_topics="", ec_region="", ec_speakers="")
                    attach_context(new_meta, clean)
                    ids.append(mid)
                    documents.append(clean)
                    metadatas.append(new_meta)
            if ids:
                embeddings = self._embedder.encode(documents)
                self._chroma.memories.update(
                    ids=ids,
                    documents=documents,
                    embeddings=[e.tolist() for e in embeddings],
                    metadatas=metadatas,
                )
            findings.extend(self._chroma.summaries.scan_credentials(fix=fix))
            return findings

    def load_embedded(self, memories: Iterable[EmbeddedMemory]) -> int:
        """Store memories that come with their chunks and their vectors.

        Writes the records :meth:`store` would write, without what makes
        ``store`` slow or selective: nothing is chunked, summarised or
        embedded, no duplicate is looked for and no credential is blanked
        out.  The caller hands over everything ``store`` would have made,
        the summary of each chunk of a long memory included; what it leaves
        out is not stored.  For bulk loads of text that is known, such as the
        benchmarks' conversations.  Returns the number of chunks written.
        """
        ids: list[str] = []
        documents: list[str] = []
        vectors: list[list[float]] = []
        metadatas: list[dict[str, str | int | float]] = []
        summaries: list[tuple[str, str, Sequence[float]]] = []
        for item in memories:
            parent_id = uuid4().hex if len(item.segments) > 1 else None
            first = len(ids)
            for segment, vector in zip(item.segments, item.embeddings):
                meta = item.metadata
                if parent_id:
                    meta = meta.model_copy(update={"parent_id": parent_id})
                memory = Memory(content=segment, metadata=meta)
                record = chroma_metadata(memory, item.metadata.tags)
                # Always set, so recall can filter on it for one chunk or many.
                record["parent_id"] = parent_id or memory.id
                ids.append(memory.id)
                documents.append(segment)
                vectors.append(list(vector))
                metadatas.append(record)
            summaries.extend(summaries_of(item, parent_id, ids[first:]))
        with self._chroma.turn(changes_vectors=True):
            for start in range(0, len(ids), _LOAD_BATCH):
                end = start + _LOAD_BATCH
                self._chroma.memories.add(
                    ids=ids[start:end],
                    embeddings=vectors[start:end],
                    documents=documents[start:end],
                    metadatas=metadatas[start:end],
                )
            self._chroma.summaries.add_embedded(summaries)
        return len(ids)

    def update_metadata(
        self, memory_id: str, fields: dict[str, str | int | float]
    ) -> None:
        """Change metadata fields of one stored chunk; its other fields stay."""
        with self._chroma.turn():
            self._chroma.memories.update(ids=[memory_id], metadatas=[fields])

    def dump(self, *, vectors: bool = False) -> dict[str, list[dict[str, Any]]]:
        """Everything that is stored, as it is stored.

        ``memories`` (one entry per chunk) and ``summaries``, ordered by id;
        each entry is ``id``, ``content``, ``metadata`` and, with *vectors*,
        ``vector``.  Asking for the vectors of an index that lacks some (see
        :meth:`unreadable_vectors`) raises ChromaDB's error.
        """
        with self._chroma.turn():
            return {
                "memories": records_of(self._chroma.memories, vectors=vectors),
                "summaries": self._chroma.summaries.records(vectors=vectors),
            }

    def unreadable_vectors(self) -> int:
        """How many memories and summaries have no vector in the index.

        Such a record is stored but cannot be found; searching and changing
        the store is refused until :meth:`reindex` has repaired it (see
        :meth:`ChromaStore.unreadable_vectors`).
        """
        return self._chroma.unreadable_vectors()

    def reindex(
        self, progress: Callable[[int, int], None] | None = None
    ) -> dict[str, int]:
        """Embed every memory and summary again and build the vector index anew.

        *progress* is called with the number of records done and the total.
        Returns how many ``memories`` and ``summaries`` were embedded (see
        :meth:`ChromaStore.reindex`).
        """
        return self._chroma.reindex(progress)

    def get_by_ids(self, ids: list[str]) -> list[Memory]:
        """Retrieve specific memories by ID (used by thalamic buffer)."""
        if not ids:
            return []
        with self._chroma.turn():
            result = self._chroma.memories.get(
                ids=ids, include=["documents", "metadatas"]
            )
            _docs = result["documents"]
            _metas = result["metadatas"]
            if _docs is None or _metas is None:
                return []
            memories: list[Memory] = []
            for i, mid in enumerate(result["ids"]):
                chroma_meta = dict(_metas[i])
                memories.append(
                    Memory(
                        id=mid,
                        content=_docs[i],
                        metadata=MemoryMetadata.from_chroma(chroma_meta),
                        access_count=int(chroma_meta.get("access_count") or 0),
                        created_at=datetime.fromisoformat(
                            str(chroma_meta["created_at"])
                        ),
                        last_accessed=datetime.fromisoformat(
                            str(chroma_meta["last_accessed"])
                        ),
                    )
                )
            return memories
