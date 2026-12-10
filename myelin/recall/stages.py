"""Ranking stages of recall: what each does to a score.

:func:`score_in_context` turns one search hit's similarity into its first
score.  The other functions take the candidates of one recall and adjust
their scores (or drop some).  None touches storage, and ``RecallPipeline``
decides which run and in what order; none of them sorts, so the caller
controls where ties are settled.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import TYPE_CHECKING, Any

from ..models import RecallResult, ScoreStep
from ..store.entorhinal import detect_query_speakers, topic_overlap
from .time_cells import memory_day, parse_temporal_reference, recency_boost

if TYPE_CHECKING:
    from ..config import MyelinSettings
    from ..store.neocortex import SemanticNetwork
    from .reranker import Neocortex

logger = logging.getLogger(__name__)

# A multiplication of the score and what the stage measured, if it is a number.
Boost = tuple[float, float | None]


def speakers_in_query(query: str, metas: list[dict[str, Any]]) -> list[str]:
    """The speakers of the candidates' conversations that *query* names."""
    all_speakers: set[str] = set()
    for m in metas:
        sp_raw = str(m.get("ec_speakers", ""))
        if sp_raw:
            all_speakers.update(s.strip() for s in sp_raw.split(",") if s.strip())
    if all_speakers:
        return detect_query_speakers(query, sorted(all_speakers))
    return []


def score_in_context(
    similarity: float,
    meta: dict[str, Any],
    record_id: str,
    *,
    query_kws: list[str],
    query_speakers: list[str],
    gist_scores: dict[str, float],
    ref_ordinal: int,
    cfg: MyelinSettings,
) -> tuple[float, list[ScoreStep]]:
    """A search hit's score: its similarity times the context boosts.

    The boosts are multiplicative and independent of each other: shared
    topic keywords, a speaker the query names, a matching gist of the
    memory's session, and a gentle preference for recent memories.
    Returns the score and the step each boost that applied left behind.
    """
    score = similarity
    steps = [ScoreStep("similarity", score)]
    boosts: tuple[tuple[str, Boost | None], ...] = (
        ("topic_overlap", _topic_overlap(meta, query_kws, cfg.entorhinal_boost)),
        ("speaker", _named_speaker(meta, query_speakers, cfg.speaker_boost)),
        ("gist", _session_gist(meta, record_id, gist_scores, cfg.perirhinal_boost)),
        ("recency", _recency(meta, ref_ordinal, cfg.recency_half_life_days)),
    )
    for stage, boost in boosts:
        if boost is not None:
            factor, signal = boost
            score *= factor
            steps.append(ScoreStep(stage, score, signal))
    return score, steps


def _topic_overlap(
    meta: dict[str, Any], query_kws: list[str], weight: float
) -> Boost | None:
    """Entorhinal re-ranking: boost by topic keyword overlap."""
    if not query_kws:
        return None
    mem_topics_raw = str(meta.get("ec_topics", ""))
    mem_kws = mem_topics_raw.split(",") if mem_topics_raw else []
    overlap = topic_overlap(query_kws, mem_kws)
    if overlap > 0:
        return 1.0 + weight * overlap, overlap
    return None


def _named_speaker(
    meta: dict[str, Any], query_speakers: list[str], weight: float
) -> Boost | None:
    """Source monitoring: when the query mentions a speaker, prefer chunks
    where that speaker is present (the "who" coordinate of the context)."""
    mem_speakers_raw = str(meta.get("ec_speakers", ""))
    if not query_speakers or not mem_speakers_raw:
        return None
    mem_speakers = {s.strip().lower() for s in mem_speakers_raw.split(",")}
    if any(qs.lower() in mem_speakers for qs in query_speakers):
        return 1.0 + weight, None
    return None


def _session_gist(
    meta: dict[str, Any], record_id: str, gist_scores: dict[str, float], weight: float
) -> Boost | None:
    """Perirhinal gist boost: session familiarity signal."""
    if not gist_scores:
        return None
    pid = str(meta.get("parent_id", ""))
    s_score = gist_scores.get(pid) or gist_scores.get(record_id, 0.0)
    if s_score > 0:
        return 1.0 + weight * s_score, s_score
    return None


def _recency(meta: dict[str, Any], ref_ordinal: int, half_life: int) -> Boost | None:
    """Soft recency gradient: a gentle boost for newer memories.

    Uses the session_date ordinal if available; this implements the temporal
    context model's recency bias as a continuous signal rather than a step
    function (time cells only fire on explicit temporal queries).  At most
    about 10% for very recent memories, tapering to nothing for old ones.
    """
    if half_life > 0 and ref_ordinal > 0:
        sess_ord = int(meta.get("session_date") or 0)
        if sess_ord > 0:
            r_boost = recency_boost(sess_ord, ref_ordinal, half_life)
            return 1.0 + 0.1 * r_boost, r_boost
    return None


def sort_by_score(results: list[RecallResult]) -> None:
    """Best first.  The sort is stable: equal scores keep their order."""
    results.sort(key=lambda r: r.score, reverse=True)


def memory_key(result: RecallResult) -> str:
    """Identity of the stored memory a result belongs to.

    All chunks of one ``store()`` call share a ``parent_id``.  Diversity and
    evidence aggregation group on that — never on ``scope``, which in real
    use is a broad domain label ("auth") shared by many unrelated memories.
    """
    return result.memory.metadata.parent_id or result.memory.id


def blend_with_reranker(
    query: str,
    results: list[RecallResult],
    reranker: Neocortex,
    alpha: float,
    stage: str = "reranker",
    min_spread: float = 0.0,
) -> None:
    """Replace each score with a blend of the cross-encoder's and its own.

    The step it records carries the cross-encoder's raw score as its signal.

    *min_spread* guards against a cross-encoder with no opinion.  When it
    finds none of the candidates relevant, its scores differ only by noise;
    rescaling that noise to the full range would let it outvote the previous
    score.  A spread below *min_spread* is therefore divided by *min_spread*
    instead, so the cross-encoder's say shrinks with its spread.

    Both are scaled to the range 0 to 1 over this candidate list first, so the result is
    ``alpha * cross-encoder + (1 - alpha) * previous score``.
    """
    ce_scores = reranker.rerank(query, [r.memory.content for r in results])
    ce_min = min(ce_scores)
    ce_max = max(ce_scores)
    ce_range = max(ce_max - ce_min, min_spread) if ce_max > ce_min else 1.0
    bi_scores = [r.score for r in results]
    bi_min = min(bi_scores)
    bi_max = max(bi_scores)
    bi_range = bi_max - bi_min if bi_max > bi_min else 1.0
    for r, ce_raw, bi_raw in zip(results, ce_scores, bi_scores):
        ce_norm = (ce_raw - ce_min) / ce_range if ce_max > ce_min else 0.5
        bi_norm = (bi_raw - bi_min) / bi_range if bi_max > bi_min else 0.5
        r.score = alpha * ce_norm + (1.0 - alpha) * bi_norm
        r.note(stage, ce_raw)


def boost_time_window(
    query: str,
    results: list[RecallResult],
    reference_date: datetime | None,
    boost: float,
) -> bool:
    """Add *boost* to memories dated inside the period the query names.

    Returns whether the query named a period ("yesterday", "3 days ago").
    The boost is additive and applied after the reranker blend, so a match
    on the date survives even when the cross-encoder disagrees.
    """
    if reference_date is None:
        return False
    window = parse_temporal_reference(query, reference_date)
    if not window:
        return False
    start, end = window
    for r in results:
        if start <= memory_day(r.memory.metadata.tags, r.memory.created_at) <= end:
            r.score += boost
            r.note("time_window")
    return True


def limit_per_memory(results: list[RecallResult], k: int) -> list[RecallResult]:
    """Keep at most *k* chunks of any one stored memory (0 = no limit).

    Lateral inhibition: one long document cannot fill the results.  Expects
    *results* best first; the survivors keep their order.
    """
    if k <= 0:
        return results
    counts: dict[str, int] = {}
    kept: list[RecallResult] = []
    for r in results:
        key = memory_key(r)
        count = counts.get(key, 0)
        if count < k:
            kept.append(r)
            counts[key] = count + 1
    return kept


def boost_shared_evidence(results: list[RecallResult], boost: float) -> None:
    """Boost the best chunk of a memory that has several chunks among the candidates.

    A memory matching in more than one place is more likely the right one.
    The bonus grows with the logarithm of the number of extra chunks.
    """
    by_memory: dict[str, list[RecallResult]] = {}
    for r in results:
        by_memory.setdefault(memory_key(r), []).append(r)
    for chunks in by_memory.values():
        if len(chunks) > 1:
            sort_by_score(chunks)
            chunks[0].score *= 1.0 + math.log1p(len(chunks) - 1) * boost
            chunks[0].note("shared_evidence", float(len(chunks)))


def boost_related_entities(
    results: list[RecallResult],
    keywords: list[str],
    network: SemanticNetwork,
    cfg: MyelinSettings,
) -> bool:
    """Boost results that mention entities linked to the query's keywords.

    Spreading activation over the entity graph (Collins & Loftus 1975).
    Returns whether any related entity was found.
    """
    related = network.spread(
        keywords,
        max_depth=cfg.spreading_max_depth,
        min_weight=0.3,
        top_k=cfg.spreading_top_k,
    )
    if not related:
        return False
    for r in results:
        before = r.score
        content_lower = r.memory.content.lower()
        for entity, activation in related:
            if entity in content_lower:
                r.score *= 1.0 + cfg.spreading_boost * min(activation, 2.0)
        if r.score != before:
            r.note("related_entities")
    return True
