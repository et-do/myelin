"""Hippocampus — episodic memory store via ChromaDB vector embeddings.

The core of Myelin. Stores memories as vector embeddings with context
metadata for filtered retrieval. Handles:
- Embedding and storage
- Similarity search with context metadata filtering
- Access tracking (timestamps + counts) for decay and reinforcement
"""

from __future__ import annotations

import logging
import shutil
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import chromadb

from ..config import MyelinSettings, settings
from ..errors import DamagedIndexError
from ..lock import DataDirLock
from ..log import suppress_noisy_loggers
from ..models import Memory, MemoryMetadata, RecallResult, ScoreStep
from ..recall.query_planner import plan as plan_query
from ..recall.reranker import Neocortex
from ..recall.stages import (
    blend_with_reranker,
    boost_related_entities,
    boost_shared_evidence,
    boost_time_window,
    limit_per_memory,
    sort_by_score,
)
from ..recall.time_cells import (
    has_relative_temporal_expression,
    naive_local,
    parse_temporal_reference,
    recency_boost,
)
from .amygdala import passes_gate
from .chunking import chunk
from .entorhinal import (
    extract_keywords,
    topic_overlap,
)
from .index_cache import make_room
from .migrations import migrate, stored_version
from .neocortex import SemanticNetwork
from .perirhinal import SummaryIndex, summarise
from .prefrontal import classify_memory_type
from .records import EmbeddedMemory, attach_context, chroma_metadata, records_of
from .redaction import redact
from .reindex import finish_interrupted, index_directories, rebuild, unreadable

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

suppress_noisy_loggers()

logger = logging.getLogger(__name__)

# How long an operation waits for another process to finish its turn.
_TURN_WAIT_SECONDS = 60.0

# ChromaDB limits how many records one call may add.
_LOAD_BATCH = 5000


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


def _matches_where(meta: dict[str, Any], where: dict[str, Any]) -> bool:
    """Check if a metadata dict satisfies a ChromaDB-style where clause.

    Supports equality, $in and $and clauses (the only forms we build
    via _build_where).  Used to filter direct-ID gist injection results
    that bypass ChromaDB's where parameter.
    """
    if "$and" in where:
        return all(_matches_where(meta, clause) for clause in where["$and"])
    for key, val in where.items():
        actual = meta.get(key)
        if isinstance(val, dict):
            if actual not in val["$in"]:
                return False
        elif actual != val:
            return False
    return True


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
        make_room()  # before ChromaDB opens anything: see index_cache.py
        self._settings = cfg or settings
        self._embedder: Any = embedder or _LazyEmbedder(self._settings.embedding_model)
        # Neocortex — optional cross-encoder for deliberative re-ranking
        self._reranker = reranker
        # Semantic network — optional entity graph for spreading activation
        self._semantic_network = semantic_network
        # Concurrency safety — RLock allows re-entrant calls from same thread
        self._lock = threading.RLock()
        # Set when other processes may work on the same directory; they and
        # this store then take turns (see _turn and myelin.lock).
        self._shared: DataDirLock | None = None
        self._index = _IndexCopy()
        self._turn_depth = 0
        self._turn_advanced = False
        self._client: Any = None
        self._collection: Any = None
        if client is not None or ephemeral:
            # An in-memory client shares its state between instances, so each
            # store gets collections of its own.
            self._client = client or chromadb.EphemeralClient()
            self._coll_name = f"memories_{uuid4().hex[:12]}"
            self._summaries_name = self._coll_name.replace("memories", "summaries")
            self._open_collections()
            migrate(self._collection)
        else:
            self._settings.ensure_dirs()
            self._coll_name = "memories"
            self._summaries_name = "summaries"
            self._chroma_path = str(self._settings.data_dir / "chroma")
            with _index_copies_lock:
                self._index = _index_copies.setdefault(self._chroma_path, _IndexCopy())
            self._shared = DataDirLock(self._settings.data_dir)
            try:
                # Migrations change metadata only, so the others' copies of
                # the vector index stay valid.
                with self._turn():
                    migrate(self._collection)
            except BaseException:
                self.close()
                raise

    def _open_collections(self) -> None:
        if self._shared is not None:
            # A reindex of an earlier process may have been stopped half way.
            finish_interrupted(self._client, (self._coll_name, self._summaries_name))
        self._collection = self._client.get_or_create_collection(
            name=self._coll_name,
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

    @contextmanager
    def _turn(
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

        A later operation opens them again.
        """
        with self._lock:
            if self._shared is not None:
                self._release_client()
                if self._index.clients == 0:
                    # The next store loads the index from disk and looks at
                    # it with fresh eyes.
                    self._index.unreadable = None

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
        with self._turn(changes_vectors=True):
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

        existing_sim: list[float] = []
        nearest_parent_id: str | None = None
        if self._collection.count() > 0:
            hits = self._collection.query(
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
        replaced_id: str | None = None
        if not ok:
            if overwrite and reason.startswith("near-duplicate") and nearest_parent_id:
                # Remove the stale memory so the replacement can be stored.
                self._delete_memory_by_parent_id(nearest_parent_id)
                replaced_id = nearest_parent_id
            else:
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
            # Short content — store as single memory (original path)
            memory = Memory(content=content, metadata=meta)
            chroma_meta = chroma_metadata(memory, meta.tags)
            # Set parent_id = memory.id so gist-guided recall can
            # filter on parent_id uniformly (single + multi chunk).
            chroma_meta["parent_id"] = memory.id
            self._collection.add(
                ids=[memory.id],
                embeddings=[embedding],
                documents=[content],
                metadatas=[chroma_meta],
            )
            # Perirhinal gist for single-chunk memories
            try:
                gist = summarise(content)
                if gist:
                    self._summaries.add(memory.id, gist)
            except Exception:
                logger.warning("Gist indexing failed for %s", memory.id, exc_info=True)
            if replaced_id:
                memory.replaced_id = replaced_id
            return memory

        # Long content — store each chunk with shared parent_id
        parent_id = uuid4().hex

        # Batch-encode all chunks at once (much faster than one-at-a-time)
        seg_embeddings = self._embedder.encode(segments)

        ids: list[str] = []
        documents: list[str] = []
        embeddings: list[list[float]] = []
        metadatas: list[dict[str, Any]] = []
        first_memory: Memory | None = None

        for seg, seg_emb in zip(segments, seg_embeddings):
            chunk_meta = meta.model_copy(update={"parent_id": parent_id})
            memory = Memory(content=seg, metadata=chunk_meta)

            ids.append(memory.id)
            documents.append(seg)
            embeddings.append(seg_emb.tolist())
            chroma_m = chroma_metadata(memory, meta.tags)
            metadatas.append(chroma_m)

            if first_memory is None:
                first_memory = memory

        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

        # Perirhinal gist — session-level summary under parent_id.
        # Wrapped in try/except so chunks remain stored even if gist
        # indexing fails (partial data is better than rollback).
        try:
            gist = summarise(content)
            if gist:
                self._summaries.add(parent_id, gist)

            # Per-chunk gists: each chunk gets its own gist in the summary
            # index.  This gives the perirhinal pathway finer-grained
            # coverage — a specific fact buried in one chunk can be
            # matched even if the session-level gist misses it.
            for chunk_id, seg in zip(ids, segments):
                chunk_gist = summarise(seg)
                if chunk_gist:
                    self._summaries.add(chunk_id, chunk_gist)
        except Exception:
            logger.warning(
                "Gist indexing failed for parent %s",
                parent_id,
                exc_info=True,
            )

        if first_memory is not None and replaced_id:
            first_memory.replaced_id = replaced_id
        return first_memory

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

        Retrieval pipeline:
        1. PFC query planning — auto-infer type/scope filters
        2. Perirhinal gist search — wide session-level familiarity scores
        3. Dual-pathway chunk retrieval — filtered + unfiltered, merged
        4. Entorhinal re-ranking — topic keyword overlap boost
        5. Perirhinal re-ranking — gist-matched session boost
        6. Sort by composite score
        7. Gist retrieval pathway — inject sessions from gist matches
        8. Cross-encoder score fusion — CE evaluates full pool
        9. Time-cell boost — temporal reference matching (post-CE)
        10. Lateral inhibition — enforce diversity on ranked list
        11. Multi-probe — CE-score pool merge of keyword + entity probes
        12. Spreading activation — entity-graph post-retrieval boost
        13. Trim to n
        """
        with self._turn(searches=True):
            return self._recall_impl(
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

    def _recall_impl(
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
        if self._collection.count() == 0:
            return []
        cfg = self._settings

        # Auto-infer reference_date: when no explicit date is provided,
        # check if the query contains a relative temporal expression
        # (e.g. "3 days ago", "last Tuesday").  If so, use "now" as the
        # reference date so that time-cell and recency features activate.
        # Named months ("in June") are excluded — they need calendar-year
        # context that the caller must supply.
        if reference_date is None and has_relative_temporal_expression(query):
            reference_date = datetime.now(UTC)
        if reference_date is not None:
            reference_date = naive_local(reference_date)

        n = min(n_results or cfg.default_n_results, self._collection.count())

        def probe(q: str) -> list[RecallResult]:
            # Each probe returns three times what the caller asked for, so
            # the stages below have candidates to choose from.
            return self._recall_single(
                q,
                n_results=n * 3,
                project=project,
                language=language,
                scope=scope,
                memory_type=memory_type,
                agent_id=agent_id,
                auto_filter=auto_filter,
                reference_date=reference_date,
            )

        if cfg.multiprobe:
            results = self._multi_probe(query, probe, reference_date)
        else:
            results = probe(query)

        # Session evidence aggregation: several chunks of one memory among
        # the candidates make that memory a likelier match.
        if cfg.session_aggregation_boost > 0 and len(results) > 1:
            boost_shared_evidence(results, cfg.session_aggregation_boost)
            sort_by_score(results)

        # Spreading activation: boost results containing entities related
        # to the query via the semantic network.
        neo = self._semantic_network
        if neo is not None and cfg.spreading_activation and results:
            query_kws = extract_keywords(query, top_n=5)
            if query_kws:
                try:
                    if boost_related_entities(results, query_kws, neo, cfg):
                        sort_by_score(results)
                except Exception:
                    logger.warning("Spreading activation boost failed", exc_info=True)

        # Final lateral inhibition: each probe already limited chunks per
        # memory, but merging can reunite chunks of one memory across probes.
        results = limit_per_memory(results, cfg.lateral_k)[:n]

        # Update access tracking for recalled memories
        self._bump_access([r.memory for r in results])

        logger.debug("recall returning %d results", len(results))

        return results

    def _multi_probe(
        self,
        query: str,
        probe: Callable[[str], list[RecallResult]],
        reference_date: datetime | None,
    ) -> list[RecallResult]:
        """Run the query three ways and merge the candidates, best first.

        Each probe runs the full single-query pipeline, cross-encoder
        included.  The probes widen the candidate pool; the merged pool is
        then scored once more against the original query, because the
        cross-encoder scores of the keyword and expanded probes are not
        comparable with the first probe's.  (Reciprocal-rank fusion would
        flatten the score distribution and cost ranking precision.)
        """
        cfg = self._settings

        # Probe 1: the query as asked.
        r1 = probe(query)

        # Probe 2: its keywords only.
        query_kws = extract_keywords(query, top_n=8)
        r2 = probe(" ".join(query_kws) if query_kws else query)

        # Probe 3: the query plus entities the graph links to its keywords.
        r3: list[RecallResult] = []
        neo = self._semantic_network
        if neo is not None and cfg.spreading_activation and query_kws:
            try:
                related = neo.spread(
                    query_kws,
                    max_depth=1,
                    min_weight=0.3,
                    top_k=5,
                )
                if related:
                    expansion = " ".join(ent for ent, _ in related)
                    r3 = probe(f"{query} {expansion}")
            except Exception:
                logger.warning("Spreading activation probe failed", exc_info=True)

        # Merge: one entry per memory, keeping its highest score.
        best: dict[str, RecallResult] = {}
        found_by: dict[str, str] = {}
        for name, probe_results in (("query", r1), ("keywords", r2), ("expanded", r3)):
            for r in probe_results:
                mid = r.memory.id
                if mid not in best or r.score > best[mid].score:
                    best[mid] = r
                    found_by[mid] = name
        results = list(best.values())
        for r in results:
            r.note(f"probe_{found_by[r.memory.id]}")

        logger.debug(
            "multi-probe merge: p1=%d p2=%d p3=%d unique=%d",
            len(r1),
            len(r2),
            len(r3),
            len(results),
        )

        # Half the usual reranker weight: the scores being blended already
        # contain each probe's own cross-encoder pass, so the full weight
        # would make the cross-encoder count for about 84%.
        if self._reranker is not None and cfg.neocortex_rerank and len(results) > 1:
            blend_with_reranker(
                query,
                results,
                self._reranker,
                cfg.neocortex_weight * 0.5,
                stage="merged_reranker",
                min_spread=cfg.neocortex_min_spread,
            )

        # The blend rescaled every score, so the time-window boost each
        # probe applied has to be applied again.
        boost_time_window(query, results, reference_date, cfg.temporal_boost)

        sort_by_score(results)
        return results

    def _recall_single(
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
        """One probe: search, score, re-rank and thin out candidates for *query*."""
        if self._collection.count() == 0:
            return []
        cfg = self._settings

        # PFC inhibitory gating — auto-infer filters from query
        auto_memory_type: str | None = None
        auto_scope: str | None = None
        if auto_filter:
            qplan = plan_query(query)
            if memory_type is None and qplan.memory_type is not None:
                auto_memory_type = qplan.memory_type
            if scope is None and qplan.scope_hint is not None:
                auto_scope = qplan.scope_hint

        n = min(n_results or cfg.default_n_results, self._collection.count())
        embedding = self._embedder.encode(query).tolist()

        # Entorhinal cortex — extract query context coordinates
        query_kws = extract_keywords(query, top_n=5)

        # Over-retrieve for re-ranking headroom (configurable factor)
        n_retrieve = min(n * cfg.recall_over_factor, self._collection.count())

        # Perirhinal cortex — wide gist search for session familiarity
        gist_scores: dict[str, float] = {}
        if self._summaries.count() > 0:
            gist_k = min(cfg.perirhinal_top_k, self._summaries.count())
            gist_scores = dict(self._summaries.search(embedding, n_results=gist_k))

        # Explicit filters only; the inferred ones get their own search.
        base_where = self._build_where(
            project=project,
            language=language,
            scope=scope,
            memory_type=memory_type,
            agent_id=agent_id,
        )
        auto_where: dict[str, Any] | None = None
        if auto_memory_type or auto_scope:
            auto_where = self._build_where(
                project=project,
                language=language,
                scope=scope or auto_scope,
                memory_type=memory_type or auto_memory_type,
                agent_id=agent_id,
            )

        found = self._search(
            query, embedding, n_retrieve, base_where, auto_where, reference_date
        )
        if (
            found["documents"] is None
            or found["metadatas"] is None
            or found["distances"] is None
        ):
            return []

        results = self._score_candidates(
            query, query_kws, found, gist_scores, reference_date
        )
        sort_by_score(results)

        if gist_scores:
            self._inject_gist_results(gist_scores, base_where, embedding, results)

        # Neocortex deliberative re-ranking: the cross-encoder reads each
        # (query, passage) pair jointly.  It runs on the full candidate pool
        # BEFORE lateral inhibition, so diversity is enforced on its ranking
        # rather than removing candidates it might have promoted.
        if self._reranker is not None and cfg.neocortex_rerank and results:
            blend_with_reranker(
                query,
                results,
                self._reranker,
                cfg.neocortex_weight,
                min_spread=cfg.neocortex_min_spread,
            )
            sort_by_score(results)

        # Time-cell boost, after the blend so it survives the rescaling.
        if boost_time_window(query, results, reference_date, cfg.temporal_boost):
            sort_by_score(results)

        return limit_per_memory(results, cfg.lateral_k)[:n]

    def _search(
        self,
        query: str,
        embedding: list[float],
        n_retrieve: int,
        base_where: dict[str, Any] | None,
        auto_where: dict[str, Any] | None,
        reference_date: datetime | None,
    ) -> Any:
        """Vector search for one probe: up to three searches, merged by distance.

        - With the caller's filters.
        - With the filters inferred from the query as well, when there are
          any.  Both run so an inferred filter cannot exclude a relevant
          memory that does not match the predicted type.
        - Restricted to the period the query names, when it names one: the
          right memory is much easier to find in that smaller haystack.
        """

        def search(where: dict[str, Any] | None) -> Any:
            return self._collection.query(
                query_embeddings=[embedding],
                n_results=n_retrieve,
                where=where if where else None,
                include=["documents", "metadatas", "distances"],
            )

        if auto_where:
            found: Any = self._merge_results(
                search(auto_where), search(base_where), n_retrieve
            )
        else:
            found = search(base_where)

        if reference_date is not None:
            date_range = parse_temporal_reference(query, reference_date)
            if date_range:
                t_start, t_end = date_range
                temporal_clauses: list[dict[str, Any]] = [
                    {"session_date": {"$gte": t_start.toordinal()}},
                    {"session_date": {"$lte": t_end.toordinal()}},
                ]
                if base_where:
                    temporal_clauses.append(base_where)
                try:
                    in_period = search({"$and": temporal_clauses})
                    found = self._merge_results(found, in_period, n_retrieve)
                except Exception:
                    logger.warning("Temporal recall filter failed", exc_info=True)
        return found

    def _score_candidates(
        self,
        query: str,
        query_kws: list[str],
        found: Any,
        gist_scores: dict[str, float],
        reference_date: datetime | None,
    ) -> list[RecallResult]:
        """Turn search hits into results: similarity times the context boosts.

        The boosts are multiplicative and independent of each other: shared
        topic keywords, a speaker the query names, a matching gist of the
        memory's session, and a gentle preference for recent memories.
        """
        cfg = self._settings
        result_ids = found["ids"][0]
        result_docs = found["documents"][0]
        result_metas = found["metadatas"][0]
        result_dists = found["distances"][0]

        # Reference ordinal for recency gradient (0 = disabled)
        ref_ordinal = reference_date.toordinal() if reference_date is not None else 0

        # Source monitoring: detect known speakers mentioned in the query.
        # Collect all unique speakers from retrieved chunks, then check
        # which ones the query references.
        query_speakers: list[str] = []
        if cfg.speaker_boost > 0:
            all_speakers: set[str] = set()
            for m in result_metas:
                sp_raw = str(m.get("ec_speakers", ""))
                if sp_raw:
                    all_speakers.update(
                        s.strip() for s in sp_raw.split(",") if s.strip()
                    )
            if all_speakers:
                from .entorhinal import detect_query_speakers

                query_speakers = detect_query_speakers(query, sorted(all_speakers))

        results: list[RecallResult] = []
        for i, doc in enumerate(result_docs):
            chroma_meta = dict(result_metas[i])
            score = 1.0 - result_dists[i]  # cosine distance → similarity
            steps = [ScoreStep("similarity", score)]

            # Entorhinal re-ranking: boost by topic keyword overlap
            if query_kws:
                mem_topics_raw = str(chroma_meta.get("ec_topics", ""))
                mem_kws = mem_topics_raw.split(",") if mem_topics_raw else []
                overlap = topic_overlap(query_kws, mem_kws)
                if overlap > 0:
                    score *= 1.0 + cfg.entorhinal_boost * overlap
                    steps.append(ScoreStep("topic_overlap", score, overlap))

            # Source monitoring boost: when the query mentions a speaker,
            # prefer chunks where that speaker is present (the "who"
            # coordinate in the EC context system).
            if query_speakers:
                mem_speakers_raw = str(chroma_meta.get("ec_speakers", ""))
                if mem_speakers_raw:
                    mem_speakers = {
                        s.strip().lower() for s in mem_speakers_raw.split(",")
                    }
                    for qs in query_speakers:
                        if qs.lower() in mem_speakers:
                            score *= 1.0 + cfg.speaker_boost
                            steps.append(ScoreStep("speaker", score))
                            break

            # Perirhinal gist boost: session familiarity signal
            if gist_scores:
                pid = str(chroma_meta.get("parent_id", ""))
                s_score = gist_scores.get(pid) or gist_scores.get(result_ids[i], 0.0)
                if s_score > 0:
                    score *= 1.0 + cfg.perirhinal_boost * s_score
                    steps.append(ScoreStep("gist", score, s_score))

            # Soft recency gradient: gentle boost for newer memories.
            # Uses the session_date ordinal if available; this implements
            # the temporal context model's recency bias as a continuous
            # signal rather than a step function (time cells only fire
            # on explicit temporal queries).
            half_life = cfg.recency_half_life_days
            if half_life > 0 and ref_ordinal > 0:
                sess_ord = int(chroma_meta.get("session_date") or 0)
                if sess_ord > 0:
                    r_boost = recency_boost(sess_ord, ref_ordinal, half_life)
                    # Apply as gentle multiplicative factor: max ~10% boost
                    # for very recent memories tapering to ~0% for old ones
                    score *= 1.0 + 0.1 * r_boost
                    steps.append(ScoreStep("recency", score, r_boost))

            memory = Memory(
                id=result_ids[i],
                content=doc,
                metadata=MemoryMetadata.from_chroma(chroma_meta),
                access_count=int(chroma_meta.get("access_count") or 0),
                created_at=datetime.fromisoformat(str(chroma_meta["created_at"])),
                last_accessed=datetime.fromisoformat(str(chroma_meta["last_accessed"])),
            )
            results.append(RecallResult(memory=memory, score=score, steps=steps))
        return results

    # ------------------------------------------------------------------
    # Forget
    # ------------------------------------------------------------------

    def _delete_chunks(self, ids: list[str]) -> int:
        """Delete chunks by ID, along with gists that no longer describe anything.

        Caller must hold self._lock.  A per-chunk gist goes with its chunk; a
        memory-level gist goes once the last chunk of that memory is gone.
        Returns the number of chunks that existed and were deleted.
        """
        if not ids:
            return 0
        found = self._collection.get(ids=ids, include=["metadatas"])
        found_ids: list[str] = found["ids"]
        if not found_ids:
            return 0
        parent_ids = {
            str(meta.get("parent_id") or mid)
            for mid, meta in zip(found_ids, found["metadatas"] or [])
        }
        self._collection.delete(ids=found_ids)
        survivors = self._collection.get(
            where={"parent_id": {"$in": sorted(parent_ids)}},
            include=["metadatas"],
        )
        surviving_parents = {
            str(meta.get("parent_id")) for meta in survivors["metadatas"] or []
        }
        orphaned = {*found_ids, *(parent_ids - surviving_parents)}
        self._summaries.delete_many(sorted(orphaned))
        return len(found_ids)

    def _delete_memory_by_parent_id(self, parent_id: str) -> None:
        """Delete every chunk and gist of one stored memory.

        Caller must hold self._lock.
        """
        chunks = self._collection.get(where={"parent_id": parent_id}, include=[])
        self._delete_chunks(chunks["ids"])

    def forget(self, memory_id: str) -> bool:
        """Remove a memory by ID — all of its chunks, not just the one named.

        Returns False when no memory has that ID.
        """
        with self._turn(changes_vectors=True):
            hit = self._collection.get(ids=[memory_id], include=["metadatas"])
            if not hit["ids"]:
                return False
            metas = hit["metadatas"] or [{}]
            parent_id = str(metas[0].get("parent_id") or memory_id)
            siblings = self._collection.get(where={"parent_id": parent_id}, include=[])
            self._delete_chunks(list({memory_id, *siblings["ids"]}))
            return True

    def forget_batch(self, memory_ids: list[str]) -> int:
        """Remove individual chunks by ID (decay, eviction). Returns count deleted."""
        with self._turn(changes_vectors=True):
            return self._delete_chunks(memory_ids)

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def count(self) -> int:
        with self._turn():
            return int(self._collection.count())

    @property
    def schema_version(self) -> int:
        """Schema version of the data on disk (see ``store.migrations``)."""
        return stored_version(self._collection)

    def check_integrity(self) -> dict[str, Any]:
        """Verify data consistency between memories and summaries."""
        with self._turn():
            mem_count = int(self._collection.count())
            summary_count = self._summaries.count()
        return {
            "memory_count": mem_count,
            "summary_count": summary_count,
            "consistent": mem_count >= summary_count,
        }

    def get_all_metadata(self) -> list[dict[str, Any]]:
        """Metadata for all memories (used by decay sweep)."""
        with self._turn():
            result = self._collection.get(include=["metadatas"])
            _metas = result["metadatas"]
            if _metas is None:
                return []
            return [{"id": id_, **meta} for id_, meta in zip(result["ids"], _metas)]

    def get_all_content(self) -> list[dict[str, str]]:
        """IDs and content for all memories (used by consolidation replay)."""
        with self._turn():
            result = self._collection.get(include=["documents"])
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
        with self._turn(changes_vectors=fix):
            stored = self._collection.get(include=["documents", "metadatas"])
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
                self._collection.update(
                    ids=ids,
                    documents=documents,
                    embeddings=[e.tolist() for e in embeddings],
                    metadatas=metadatas,
                )
            findings.extend(self._summaries.scan_credentials(fix=fix))
            return findings

    def load_embedded(self, memories: Iterable[EmbeddedMemory]) -> int:
        """Store memories that come with their chunks and their vectors.

        Writes the records :meth:`store` would write, without what makes
        ``store`` slow or selective: nothing is chunked or embedded, no
        duplicate is looked for and no credential is blanked out.  For bulk
        loads of text that is known, such as the benchmarks' conversations.
        Returns the number of chunks written.
        """
        ids: list[str] = []
        documents: list[str] = []
        vectors: list[list[float]] = []
        metadatas: list[dict[str, str | int | float]] = []
        summaries: list[tuple[str, str, Sequence[float]]] = []
        for item in memories:
            parent_id = uuid4().hex if len(item.segments) > 1 else None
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
            if item.summary and item.summary_embedding is not None:
                summaries.append(
                    (parent_id or ids[-1], item.summary, item.summary_embedding)
                )
        with self._turn(changes_vectors=True):
            for start in range(0, len(ids), _LOAD_BATCH):
                end = start + _LOAD_BATCH
                self._collection.add(
                    ids=ids[start:end],
                    embeddings=vectors[start:end],
                    documents=documents[start:end],
                    metadatas=metadatas[start:end],
                )
            self._summaries.add_embedded(summaries)
        return len(ids)

    def update_metadata(
        self, memory_id: str, fields: dict[str, str | int | float]
    ) -> None:
        """Change metadata fields of one stored chunk; its other fields stay."""
        with self._turn():
            self._collection.update(ids=[memory_id], metadatas=[fields])

    def dump(self, *, vectors: bool = False) -> dict[str, list[dict[str, Any]]]:
        """Everything that is stored, as it is stored.

        ``memories`` (one entry per chunk) and ``summaries``, ordered by id;
        each entry is ``id``, ``content``, ``metadata`` and, with *vectors*,
        ``vector``.  Asking for the vectors of an index that lacks some (see
        :meth:`unreadable_vectors`) raises ChromaDB's error.
        """
        with self._turn():
            return {
                "memories": records_of(self._collection, vectors=vectors),
                "summaries": self._summaries.records(vectors=vectors),
            }

    def unreadable_vectors(self) -> int:
        """How many memories and summaries have no vector in the index.

        Such a record is stored but cannot be found, and a search of an index
        that lacks vectors can fail or take the process down.  Releases
        before 0.7.0 could leave a directory like that (see
        :mod:`myelin.store.reindex`); :meth:`reindex` repairs it.

        Counted once per process, and again after another process changed an
        index that was found damaged.
        """
        with self._turn():
            return self._unreadable()

    def _unreadable(self) -> int:
        if self._shared is None:  # in-memory: no other process ever wrote it
            return 0
        index = self._index
        if index.unreadable is None:
            index.unreadable = (
                unreadable(self._collection) + self._summaries.unreadable()
            )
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
        with self._turn(rebuilds_index=True):
            names = (self._coll_name, self._summaries_name)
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
                self._coll_name,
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

    def get_by_ids(self, ids: list[str]) -> list[Memory]:
        """Retrieve specific memories by ID (used by thalamic buffer)."""
        if not ids:
            return []
        with self._turn():
            result = self._collection.get(ids=ids, include=["documents", "metadatas"])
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

    # ------------------------------------------------------------------
    # Gist retrieval (batched)
    # ------------------------------------------------------------------

    def _inject_gist_results(
        self,
        gist_scores: dict[str, float],
        base_where: dict[str, Any] | None,
        embedding: list[float],
        recall_results: list[RecallResult],
    ) -> None:
        """Add the best chunk of each gist-matched session that has no candidate yet.

        Perirhinal familiarity: recognising the gist of an episode can
        trigger retrieval of its details.  At most two ChromaDB calls: one
        ``$or`` query by parent_id, one ``ids=[...]`` fallback for gists of
        single chunks.
        """
        existing_ids = {r.memory.id for r in recall_results}
        existing_pids = {
            str(r.memory.metadata.parent_id or r.memory.id) for r in recall_results
        }
        candidate_pids = {
            pid
            for pid in gist_scores
            if pid not in existing_pids and pid not in existing_ids
        }
        if not candidate_pids:
            return
        pid_list = list(candidate_pids)
        includes: list[str] = ["documents", "metadatas", "embeddings"]

        # --- Batch 1: session-level gists (parent_id filter) ---
        or_clauses = [{"parent_id": pid} for pid in pid_list]
        parent_where: dict[str, Any] = (
            {"$or": or_clauses} if len(or_clauses) > 1 else or_clauses[0]
        )
        if base_where:
            parent_where = {"$and": [parent_where, base_where]}

        try:
            batch_results = self._collection.get(
                where=parent_where,
                include=includes,
            )
        except Exception:
            logger.debug(
                "Batch gist parent_id lookup failed",
                exc_info=True,
            )
            batch_results = {
                "ids": [],
                "documents": [],
                "metadatas": [],
                "embeddings": [],
            }

        # Group batch results by parent_id
        found_pids: set[str] = set()
        pid_chunks: dict[str, list[int]] = {}
        b_ids = batch_results["ids"]
        b_metas = batch_results["metadatas"] or []
        for i, meta in enumerate(b_metas):
            pid = str(meta.get("parent_id", ""))
            if pid in candidate_pids:
                found_pids.add(pid)
                pid_chunks.setdefault(pid, []).append(i)

        # --- Batch 2: per-chunk gist fallback for missing pids ---
        missing_pids = [p for p in pid_list if p not in found_pids]
        fallback_results: dict[str, Any] | None = None
        if missing_pids:
            try:
                fallback_results = self._collection.get(
                    ids=missing_pids,
                    include=includes,
                )
            except Exception:
                logger.debug(
                    "Batch gist ID fallback failed",
                    exc_info=True,
                )

        # --- Inject best chunk per pid ---
        b_docs = (
            batch_results["documents"] if batch_results["documents"] is not None else []
        )
        b_embs = (
            batch_results["embeddings"]
            if batch_results["embeddings"] is not None
            else []
        )

        for pid in pid_list:
            g_score = gist_scores.get(pid, 0.0)
            if pid in pid_chunks:
                # Session-level: pick closest chunk to query
                indices = pid_chunks[pid]
                best = self._pick_best_chunk(
                    indices,
                    b_ids,
                    b_docs,
                    b_embs,
                    b_metas,
                    embedding,
                    existing_ids,
                )
            elif fallback_results and pid in (fallback_results["ids"] or []):
                # Per-chunk gist: direct ID match
                fb_idx = fallback_results["ids"].index(pid)
                if base_where:
                    fb_meta = fallback_results["metadatas"]
                    assert fb_meta is not None
                    if not _matches_where(dict(fb_meta[fb_idx]), base_where):
                        continue
                fb_docs = (
                    fallback_results["documents"]
                    if fallback_results["documents"] is not None
                    else []
                )
                fb_embs = (
                    fallback_results["embeddings"]
                    if fallback_results["embeddings"] is not None
                    else []
                )
                fb_metas = (
                    fallback_results["metadatas"]
                    if fallback_results["metadatas"] is not None
                    else []
                )
                best = self._pick_best_chunk(
                    [fb_idx],
                    fallback_results["ids"],
                    fb_docs,
                    fb_embs,
                    fb_metas,
                    embedding,
                    existing_ids,
                )
            else:
                continue

            if best is None:
                continue
            idx, best_sim, source = best
            src_ids = source["ids"]
            src_docs = source["documents"]
            src_metas = source["metadatas"]
            chroma_meta = dict(src_metas[idx])
            mem = Memory(
                id=src_ids[idx],
                content=src_docs[idx],
                metadata=MemoryMetadata.from_chroma(chroma_meta),
                access_count=int(
                    chroma_meta.get("access_count") or 0,
                ),
                created_at=datetime.fromisoformat(
                    str(chroma_meta["created_at"]),
                ),
                last_accessed=datetime.fromisoformat(
                    str(chroma_meta["last_accessed"]),
                ),
            )
            score = best_sim * (1.0 + g_score)
            recall_results.append(
                RecallResult(
                    memory=mem,
                    score=score,
                    steps=[ScoreStep("gist_injection", score, g_score)],
                ),
            )

    @staticmethod
    def _pick_best_chunk(
        indices: list[int],
        ids: list[str],
        docs: list[str],
        embs: list[list[float]],
        metas: list[dict[str, Any]],
        query_emb: list[float],
        skip_ids: set[str],
    ) -> tuple[int, float, dict[str, Any]] | None:
        """Pick the chunk closest to query_emb from the given indices.

        Returns (best_index, similarity, source_dict) or None.
        """
        best_idx = -1
        best_sim = -1.0
        for i in indices:
            if ids[i] in skip_ids:
                continue
            sim = sum(a * b for a, b in zip(query_emb, embs[i]))
            if sim > best_sim:
                best_sim = sim
                best_idx = i
        if best_idx < 0:
            return None
        source = {
            "ids": ids,
            "documents": docs,
            "metadatas": metas,
        }
        return best_idx, best_sim, source

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _merge_results(
        filtered: Any,
        unfiltered: Any,
        n: int,
    ) -> dict[str, Any]:
        """Merge filtered and unfiltered ChromaDB results, keeping top-n by distance."""
        seen: set[str] = set()
        merged: list[tuple[str, str, dict[str, Any], float]] = []

        for source in (filtered, unfiltered):
            ids = source["ids"][0] if source["ids"] and source["ids"][0] else []
            docs = (
                source["documents"][0]
                if source["documents"] and source["documents"][0]
                else []
            )
            metas = (
                source["metadatas"][0]
                if source["metadatas"] and source["metadatas"][0]
                else []
            )
            dists = (
                source["distances"][0]
                if source["distances"] and source["distances"][0]
                else []
            )

            for i, doc_id in enumerate(ids):
                if doc_id not in seen:
                    seen.add(doc_id)
                    merged.append((doc_id, docs[i], dict(metas[i]), dists[i]))

        # Sort by distance (lower = better) and take top n
        merged.sort(key=lambda x: x[3])
        merged = merged[:n]

        return {
            "ids": [[m[0] for m in merged]],
            "documents": [[m[1] for m in merged]],
            "metadatas": [[m[2] for m in merged]],
            "distances": [[m[3] for m in merged]],
        }

    @staticmethod
    def _build_where(
        agent_id: str | None = None, **filters: str | None
    ) -> dict[str, Any] | None:
        clauses: list[dict[str, Any]] = [
            {k: v} for k, v in filters.items() if v is not None
        ]
        if agent_id is not None:
            # An agent sees its own memories plus the shared namespace ("").
            clauses.append({"agent_id": {"$in": sorted({agent_id, ""})}})
        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    def _bump_access(self, memories: list[Memory]) -> None:
        """Increment access count and update timestamp for recalled memories."""
        if not memories:
            return
        now = datetime.now(UTC).isoformat()
        ids = [m.id for m in memories]
        # NOTE: called within _recall_impl which already holds self._lock
        current = self._collection.get(ids=ids, include=["metadatas"])
        _metas = current["metadatas"]
        if _metas is None:
            return
        updated_metas: list[dict[str, str | int | float | bool]] = []
        for meta in _metas:
            updated = dict(meta)
            updated["access_count"] = int(updated.get("access_count") or 0) + 1
            updated["last_accessed"] = now
            updated_metas.append(updated)
        self._collection.update(
            ids=current["ids"],
            metadatas=updated_metas,
        )
