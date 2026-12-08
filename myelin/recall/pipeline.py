"""The recall pipeline: from a query to the memories that answer it.

Works on a store's two ChromaDB collections (:class:`ChromaStore`) with the
embedding model and, when there is one, the cross-encoder and the entity
graph.  What the stages do to a score is in :mod:`myelin.recall.stages`;
this module decides what is searched, in which order the stages run and what
is handed back.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from ..config import MyelinSettings
from ..models import Memory, MemoryMetadata, RecallResult, ScoreStep
from ..store.entorhinal import (
    detect_query_speakers,
    extract_keywords,
    topic_overlap,
)
from .query_planner import plan as plan_query
from .stages import (
    blend_with_reranker,
    boost_related_entities,
    boost_shared_evidence,
    boost_time_window,
    limit_per_memory,
    sort_by_score,
)
from .time_cells import (
    has_relative_temporal_expression,
    naive_local,
    parse_temporal_reference,
    recency_boost,
)

if TYPE_CHECKING:
    from ..store.chroma import ChromaStore
    from ..store.neocortex import SemanticNetwork
    from .reranker import Neocortex

logger = logging.getLogger(__name__)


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


class RecallPipeline:
    """Finds the stored memories that answer a query."""

    def __init__(
        self,
        chroma: ChromaStore,
        cfg: MyelinSettings,
        embedder: Any,
        reranker: Neocortex | None = None,
        semantic_network: SemanticNetwork | None = None,
    ) -> None:
        self._chroma = chroma
        self._settings = cfg
        self._embedder = embedder
        # Neocortex — optional cross-encoder for deliberative re-ranking
        self._reranker = reranker
        # Semantic network — optional entity graph for spreading activation
        self._semantic_network = semantic_network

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
        with self._chroma.turn(searches=True):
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
        if self._chroma.memories.count() == 0:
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

        n = min(n_results or cfg.default_n_results, self._chroma.memories.count())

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
        if self._chroma.memories.count() == 0:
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

        n = min(n_results or cfg.default_n_results, self._chroma.memories.count())
        embedding = self._embedder.encode(query).tolist()

        # Entorhinal cortex — extract query context coordinates
        query_kws = extract_keywords(query, top_n=5)

        # Over-retrieve for re-ranking headroom (configurable factor)
        n_retrieve = min(n * cfg.recall_over_factor, self._chroma.memories.count())

        # Perirhinal cortex — wide gist search for session familiarity
        gist_scores: dict[str, float] = {}
        if self._chroma.summaries.count() > 0:
            gist_k = min(cfg.perirhinal_top_k, self._chroma.summaries.count())
            gist_scores = dict(
                self._chroma.summaries.search(embedding, n_results=gist_k)
            )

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
            return self._chroma.memories.query(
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
            batch_results = self._chroma.memories.get(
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
                fallback_results = self._chroma.memories.get(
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
    # Helpers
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
        # NOTE: called within _recall_impl, which already holds a turn
        current = self._chroma.memories.get(ids=ids, include=["metadatas"])
        _metas = current["metadatas"]
        if _metas is None:
            return
        updated_metas: list[dict[str, str | int | float | bool]] = []
        for meta in _metas:
            updated = dict(meta)
            updated["access_count"] = int(updated.get("access_count") or 0) + 1
            updated["last_accessed"] = now
            updated_metas.append(updated)
        self._chroma.memories.update(
            ids=current["ids"],
            metadatas=updated_metas,
        )
