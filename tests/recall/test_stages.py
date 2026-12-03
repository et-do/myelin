"""Tests for the ranking stages of recall (myelin.recall.stages)."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from myelin.config import MyelinSettings
from myelin.models import Memory, MemoryMetadata, RecallResult
from myelin.recall.stages import (
    blend_with_reranker,
    boost_related_entities,
    boost_shared_evidence,
    boost_time_window,
    limit_per_memory,
    memory_key,
    sort_by_score,
)


def _result(
    content: str,
    score: float,
    *,
    parent: str | None = None,
    created: datetime | None = None,
) -> RecallResult:
    memory = Memory(content=content, metadata=MemoryMetadata(parent_id=parent))
    if created is not None:
        memory.created_at = created
    return RecallResult(memory=memory, score=score)


class _FixedReranker:
    """Stands in for the cross-encoder: returns the scores it was given."""

    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.seen: tuple[str, list[str]] | None = None

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        self.seen = (query, passages)
        return self.scores


class _FixedNetwork:
    """Stands in for the entity graph: returns the related entities it was given."""

    def __init__(self, related: list[tuple[str, float]]) -> None:
        self.related = related

    def spread(self, *_: object, **__: object) -> list[tuple[str, float]]:
        return self.related


class TestSortAndKey:
    def test_sorts_best_first_and_keeps_order_of_ties(self) -> None:
        a, b, c = _result("a", 0.5), _result("b", 0.9), _result("c", 0.5)
        results = [a, b, c]
        sort_by_score(results)
        assert results == [b, a, c]

    def test_chunks_share_their_parents_key(self) -> None:
        chunk = _result("part one", 0.1, parent="doc-1")
        whole = _result("a short note", 0.1)
        assert memory_key(chunk) == "doc-1"
        assert memory_key(whole) == whole.memory.id


class TestScoreRecord:
    def test_note_records_the_stage_and_the_score_it_left(self) -> None:
        result = _result("a", 0.5)
        result.score = 0.75
        result.note("some_stage", signal=3.0)
        result.score = 0.9
        result.note("another_stage")
        assert result.steps == [("some_stage", 0.75, 3.0), ("another_stage", 0.9, None)]


class TestBlendWithReranker:
    def test_blends_both_scores_on_a_zero_to_one_scale(self) -> None:
        results = [_result("first", 0.8), _result("second", 0.4)]
        reranker = _FixedReranker([-2.0, 6.0])  # raw logits; prefers "second"

        blend_with_reranker("the question", results, reranker, alpha=0.6)  # type: ignore[arg-type]

        assert reranker.seen == ("the question", ["first", "second"])
        # first: 0.6 * 0 + 0.4 * 1; second: 0.6 * 1 + 0.4 * 0
        assert [r.score for r in results] == pytest.approx([0.4, 0.6])
        # Each result records the blend and the cross-encoder's raw score.
        assert [r.steps[-1].stage for r in results] == ["reranker", "reranker"]
        assert [r.steps[-1].signal for r in results] == [-2.0, 6.0]
        assert [r.steps[-1].score for r in results] == [r.score for r in results]

    def test_weight_zero_keeps_the_original_ranking(self) -> None:
        results = [_result("first", 0.8), _result("second", 0.4)]
        blend_with_reranker("q", results, _FixedReranker([0.0, 9.0]), alpha=0.0)  # type: ignore[arg-type]
        assert [r.score for r in results] == pytest.approx([1.0, 0.0])

    def test_equal_scores_do_not_divide_by_zero(self) -> None:
        results = [_result("first", 0.5), _result("second", 0.5)]
        blend_with_reranker("q", results, _FixedReranker([3.0, 3.0]), alpha=0.6)  # type: ignore[arg-type]
        assert [r.score for r in results] == pytest.approx([0.5, 0.5])


class TestRerankerWithoutAnOpinion:
    """When the cross-encoder finds no candidate relevant, its scores differ
    only by noise.  That noise must not outvote the score the candidates
    already had."""

    def _candidates(self) -> tuple[RecallResult, RecallResult, _FixedReranker]:
        right = _result("the memory the embedding search put first", 0.9)
        other = _result("an unrelated memory", 0.5)
        # Both far below anything the model calls relevant; 0.4 apart.
        return right, other, _FixedReranker([-11.4, -11.0])

    def test_noise_is_stretched_to_the_full_range_without_the_guard(self) -> None:
        right, other, reranker = self._candidates()
        blend_with_reranker("q", [right, other], reranker, alpha=0.6)  # type: ignore[arg-type]
        assert other.score > right.score

    def test_a_spread_below_the_minimum_keeps_the_previous_order(self) -> None:
        right, other, reranker = self._candidates()
        blend_with_reranker(
            "q",
            [right, other],
            reranker,  # type: ignore[arg-type]
            alpha=0.6,
            min_spread=4.0,
        )
        assert right.score > other.score
        # The cross-encoder still counts, in proportion to its spread: 0.4 / 4.
        assert other.score == pytest.approx(0.6 * 0.1)
        assert right.score == pytest.approx(0.4)

    def test_a_real_preference_is_blended_as_before(self) -> None:
        with_guard = [_result("first", 0.8), _result("second", 0.4)]
        without = [_result("first", 0.8), _result("second", 0.4)]
        scores = [-8.0, 4.0]  # 12 points apart: a clear preference
        blend_with_reranker(
            "q", with_guard, _FixedReranker(scores), 0.6, min_spread=4.0
        )  # type: ignore[arg-type]
        blend_with_reranker("q", without, _FixedReranker(scores), 0.6)  # type: ignore[arg-type]
        assert [r.score for r in with_guard] == [r.score for r in without]


class TestBoostTimeWindow:
    def test_boosts_memories_dated_inside_the_named_period(self) -> None:
        now = datetime(2026, 12, 2, 15, 0)
        old = _result("decided three days ago", 0.2, created=now - timedelta(days=3))
        new = _result("decided today", 0.9, created=now)
        results = [new, old]

        named = boost_time_window("what did we decide 3 days ago", results, now, 0.6)

        assert named is True
        assert old.score == pytest.approx(0.8)
        assert new.score == pytest.approx(0.9)
        assert [s.stage for s in old.steps] == ["time_window"]
        assert new.steps == []

    def test_query_without_a_period_changes_nothing(self) -> None:
        now = datetime(2026, 12, 2, 15, 0)
        results = [_result("anything", 0.3, created=now)]
        assert boost_time_window("how does auth work", results, now, 0.6) is False
        assert results[0].score == 0.3

    def test_no_reference_date_changes_nothing(self) -> None:
        results = [_result("anything", 0.3)]
        assert boost_time_window("what happened yesterday", results, None, 0.6) is False
        assert results[0].score == 0.3


class TestLimitPerMemory:
    def test_keeps_the_best_k_chunks_of_each_memory(self) -> None:
        a1 = _result("doc a, part 1", 0.9, parent="a")
        a2 = _result("doc a, part 2", 0.8, parent="a")
        b1 = _result("doc b, part 1", 0.7, parent="b")
        a3 = _result("doc a, part 3", 0.6, parent="a")
        assert limit_per_memory([a1, a2, b1, a3], k=1) == [a1, b1]
        assert limit_per_memory([a1, a2, b1, a3], k=2) == [a1, a2, b1]

    def test_zero_means_no_limit(self) -> None:
        results = [_result("x", 0.9, parent="a"), _result("y", 0.8, parent="a")]
        assert limit_per_memory(results, k=0) == results

    def test_unrelated_short_memories_are_never_grouped(self) -> None:
        results = [_result("note one", 0.9), _result("note two", 0.8)]
        assert limit_per_memory(results, k=1) == results


class TestBoostSharedEvidence:
    def test_best_chunk_of_a_memory_with_several_candidates_is_boosted(self) -> None:
        weak = _result("doc a, part 1", 0.4, parent="a")
        strong = _result("doc a, part 2", 0.5, parent="a")
        alone = _result("a short note", 0.6)

        boost_shared_evidence([weak, strong, alone], boost=0.15)

        assert strong.score > 0.5
        assert weak.score == 0.4
        assert alone.score == 0.6
        assert [(s.stage, s.signal) for s in strong.steps] == [("shared_evidence", 2.0)]
        assert weak.steps == [] and alone.steps == []

    def test_more_chunks_mean_a_larger_boost(self) -> None:
        two = [_result(f"a{i}", 0.5, parent="a") for i in range(2)]
        four = [_result(f"b{i}", 0.5, parent="b") for i in range(4)]
        boost_shared_evidence(two + four, boost=0.15)
        assert four[0].score > two[0].score > 0.5


class TestBoostRelatedEntities:
    def test_results_mentioning_a_related_entity_are_boosted(self) -> None:
        cfg = MyelinSettings()
        mentions = _result("Kai Tanaka reviewed the migration", 0.5)
        other = _result("The cache is flushed nightly", 0.5)
        network = _FixedNetwork([("kai tanaka", 1.0)])

        found = boost_related_entities([mentions, other], ["migration"], network, cfg)  # type: ignore[arg-type]

        assert found is True
        assert mentions.score == pytest.approx(0.5 * (1.0 + cfg.spreading_boost))
        assert other.score == 0.5
        assert [s.stage for s in mentions.steps] == ["related_entities"]
        assert other.steps == []

    def test_nothing_related_changes_nothing(self) -> None:
        results = [_result("Kai Tanaka reviewed the migration", 0.5)]
        found = boost_related_entities(
            results,
            ["migration"],
            _FixedNetwork([]),  # type: ignore[arg-type]
            MyelinSettings(),
        )
        assert found is False
        assert results[0].score == 0.5
