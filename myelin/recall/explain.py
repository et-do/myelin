"""How a recalled memory got its score, as plain data.

``MemoryEngine.debug_recall`` reports one of these per result, and
``myelin debug-recall`` prints it.
"""

from __future__ import annotations

from typing import Any

from ..models import RecallResult, ScoreStep


def explain(
    result: RecallResult, *, rank: int, hebbian_weight: float, preview: str
) -> dict[str, Any]:
    """The scores of *result* and every ranking stage that touched it, in order.

    Each step carries the score the stage left behind and, where the stage
    measured something, that number (``signal``).  *preview* is the text to
    show for the memory.
    """
    similarity = _last(result, "similarity")
    reranked = _last(result, "merged_reranker", "reranker")
    return {
        "rank": rank,
        "id": result.memory.id,
        "final_score": round(result.score, 4),
        # Cosine similarity in the search that found the memory.
        "bi_encoder_sim": round(similarity.score, 4) if similarity else None,
        # The cross-encoder's raw score for (query, memory).
        "ce_score": (
            round(reranked.signal, 4)
            if reranked and reranked.signal is not None
            else None
        ),
        "hebbian_weight": hebbian_weight,
        "memory_type": result.memory.metadata.memory_type,
        "scope": result.memory.metadata.scope,
        "project": result.memory.metadata.project,
        "access_count": result.memory.access_count,
        "content_preview": preview,
        "steps": [
            {
                "stage": s.stage,
                "score": round(s.score, 4),
                "signal": None if s.signal is None else round(s.signal, 4),
            }
            for s in result.steps
        ],
    }


def _last(result: RecallResult, *stages: str) -> ScoreStep | None:
    """The last step of *result* that one of *stages* left."""
    return next((s for s in reversed(result.steps) if s.stage in stages), None)
