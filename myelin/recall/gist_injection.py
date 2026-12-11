"""Gist injection: a session whose summary matches the query joins the candidates.

Perirhinal familiarity: recognising the gist of an episode can trigger
retrieval of its details.  The vector search of a probe may have found no
chunk of a session whose summary matched; such a session gets its best chunk
added here.

Part of the recall pipeline: :func:`inject_gist_results` is handed the
memories collection inside the pipeline's turn and only reads it.
"""

from __future__ import annotations

import logging
from typing import Any

from ..models import RecallResult, ScoreStep
from ..store.records import memory_of

logger = logging.getLogger(__name__)

# What gist injection reads of a chunk.
_CHUNK_PARTS = ["documents", "metadatas", "embeddings"]


def _with_lists(found: dict[str, Any]) -> dict[str, Any]:
    """*found* as ChromaDB returned it, with an empty list for a missing part."""
    return {
        part: found[part] if found.get(part) is not None else []
        for part in ("ids", *_CHUNK_PARTS)
    }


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


def inject_gist_results(
    memories: Any,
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

    # --- Batch 1: session-level gists (parent_id filter) ---
    sessions = _chunks_of_sessions(memories, pid_list, base_where)
    pid_chunks: dict[str, list[int]] = {}
    for i, meta in enumerate(sessions["metadatas"]):
        pid = str(meta.get("parent_id", ""))
        if pid in candidate_pids:
            pid_chunks.setdefault(pid, []).append(i)

    # --- Batch 2: per-chunk gist fallback for missing pids ---
    missing_pids = [p for p in pid_list if p not in pid_chunks]
    singles = _chunks_by_id(memories, missing_pids) if missing_pids else None

    # --- Inject best chunk per pid ---
    for pid in pid_list:
        if pid in pid_chunks:
            # Session-level: pick closest chunk to query
            source, indices = sessions, pid_chunks[pid]
        elif singles and pid in singles["ids"]:
            # Per-chunk gist: direct ID match
            source, indices = singles, [singles["ids"].index(pid)]
            if base_where and not _matches_where(
                dict(source["metadatas"][indices[0]]), base_where
            ):
                continue
        else:
            continue

        best = _pick_best_chunk(indices, source, embedding, existing_ids)
        if best is None:
            continue
        idx, best_sim = best
        g_score = gist_scores.get(pid, 0.0)
        score = best_sim * (1.0 + g_score)
        mem = memory_of(
            source["ids"][idx],
            source["documents"][idx],
            dict(source["metadatas"][idx]),
        )
        recall_results.append(
            RecallResult(
                memory=mem,
                score=score,
                steps=[ScoreStep("gist_injection", score, g_score)],
            ),
        )


def _chunks_of_sessions(
    memories: Any, parent_ids: list[str], base_where: dict[str, Any] | None
) -> dict[str, Any]:
    """Every chunk of the sessions *parent_ids*, with its vector.

    One ``$or`` query; nothing when it fails.
    """
    or_clauses = [{"parent_id": pid} for pid in parent_ids]
    parent_where: dict[str, Any] = (
        {"$or": or_clauses} if len(or_clauses) > 1 else or_clauses[0]
    )
    if base_where:
        parent_where = {"$and": [parent_where, base_where]}
    try:
        found = memories.get(where=parent_where, include=_CHUNK_PARTS)
    except Exception:
        logger.debug("Batch gist parent_id lookup failed", exc_info=True)
        found = {"ids": []}
    return _with_lists(found)


def _chunks_by_id(memories: Any, ids: list[str]) -> dict[str, Any] | None:
    """The chunks *ids*, with their vectors: the gists of single chunks."""
    try:
        found = memories.get(ids=ids, include=_CHUNK_PARTS)
    except Exception:
        logger.debug("Batch gist ID fallback failed", exc_info=True)
        return None
    return _with_lists(found)


def _pick_best_chunk(
    indices: list[int],
    chunks: dict[str, Any],
    query_emb: list[float],
    skip_ids: set[str],
) -> tuple[int, float] | None:
    """The one of *chunks* at *indices* that is closest to *query_emb*.

    Returns its index and similarity, or None when all are in *skip_ids*.
    """
    best_idx = -1
    best_sim = -1.0
    for i in indices:
        if chunks["ids"][i] in skip_ids:
            continue
        sim = sum(a * b for a, b in zip(query_emb, chunks["embeddings"][i]))
        if sim > best_sim:
            best_sim = sim
            best_idx = i
    if best_idx < 0:
        return None
    return best_idx, best_sim
