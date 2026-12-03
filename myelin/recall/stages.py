"""Ranking stages of recall that work on a list of candidates.

Each function takes the candidates of one recall and adjusts their scores
(or drops some), without touching storage.  ``Hippocampus.recall`` decides
which run and in what order; none of them sorts, so the caller controls
where ties are settled.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import TYPE_CHECKING

from ..models import RecallResult
from .time_cells import memory_day, parse_temporal_reference

if TYPE_CHECKING:
    from ..config import MyelinSettings
    from ..store.neocortex import SemanticNetwork
    from .reranker import Neocortex

logger = logging.getLogger(__name__)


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
