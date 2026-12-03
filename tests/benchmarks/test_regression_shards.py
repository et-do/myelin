"""Tests for splitting the regression gate over machines.

The split must never lose or repeat a unit of work, and the final comparison
must refuse to score an incomplete set of results.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.regression.run import Unit, _load_shards, _shard, _units

# The shape of the full run: the scenario, 2 conversations, 54 questions.
FULL: list[Unit] = [
    ("production", "scenario"),
    ("locomo", "conv-30"),
    ("locomo", "conv-26"),
    *(("lme", f"q{i}") for i in range(54)),
]


class TestUnits:
    def test_lists_the_scenario_then_conversations_then_questions(self) -> None:
        units = _units(
            lme_subset=[{"question_id": "a"}, {"question_id": "b"}],
            locomo_subset=[{"sample_id": "conv-30"}],
        )
        assert units == [
            ("production", "scenario"),
            ("locomo", "conv-30"),
            ("lme", "a"),
            ("lme", "b"),
        ]


class TestShard:
    @pytest.mark.parametrize("count", [1, 2, 3, 6, 8])
    def test_every_unit_is_in_exactly_one_shard(self, count: int) -> None:
        shards = [_shard(FULL, i, count) for i in range(1, count + 1)]
        combined = [unit for shard in shards for unit in shard]
        assert sorted(combined) == sorted(FULL)

    def test_one_shard_gets_everything(self) -> None:
        assert sorted(_shard(FULL, 1, 1)) == sorted(FULL)

    def test_the_split_is_the_same_every_time(self) -> None:
        assert _shard(FULL, 2, 6) == _shard(FULL, 2, 6)

    def test_heavy_units_are_spread_out(self) -> None:
        """The two conversations are the slowest units; no shard gets both."""
        for i in range(1, 7):
            kinds = [kind for kind, _ in _shard(FULL, i, 6)]
            assert kinds.count("locomo") <= 1

    def test_shards_carry_similar_amounts_of_work(self) -> None:
        from benchmarks.regression.run import _COST

        loads = [
            sum(_COST[kind] for kind, _ in _shard(FULL, i, 6)) for i in range(1, 7)
        ]
        assert max(loads) - min(loads) <= _COST["locomo"]


def _write(directory: Path, index: int, count: int, **overrides: Any) -> None:
    """Write the result file shard *index* of *count* would produce."""
    done = _shard(FULL, index, count)
    data: dict[str, Any] = {
        "mode": "full",
        "shard": index,
        "of": count,
        "expected": FULL,
        "done": done,
        "production": (
            [{"id": "q", "R@5": True}] if ("production", "scenario") in done else None
        ),
        "lme": [{"question_id": qid} for kind, qid in done if kind == "lme"],
        "locomo": [{"sample_id": sid} for kind, sid in done if kind == "locomo"],
    }
    data.update(overrides)
    # CI downloads each shard's file into its own folder.
    folder = directory / f"regression-shard-{index}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"shard-{index}-of-{count}.json").write_text(json.dumps(data))


class TestLoadShards:
    def test_merges_a_complete_set(self, tmp_path: Path) -> None:
        for i in (1, 2, 3):
            _write(tmp_path, i, 3)

        merged = _load_shards(tmp_path, "full")

        assert merged["production"] == [{"id": "q", "R@5": True}]
        assert len(merged["lme"]) == 54
        assert sorted(r["sample_id"] for r in merged["locomo"]) == [
            "conv-26",
            "conv-30",
        ]

    def test_a_missing_shard_fails(self, tmp_path: Path) -> None:
        _write(tmp_path, 1, 3)
        _write(tmp_path, 3, 3)
        with pytest.raises(SystemExit, match="found \\[1, 3\\]"):
            _load_shards(tmp_path, "full")

    def test_no_results_at_all_fails(self, tmp_path: Path) -> None:
        with pytest.raises(SystemExit, match="no shard results"):
            _load_shards(tmp_path, "full")

    def test_a_shard_that_skipped_part_of_its_work_fails(self, tmp_path: Path) -> None:
        for i in (1, 2, 3):
            _write(tmp_path, i, 3)
        _write(tmp_path, 2, 3, done=_shard(FULL, 2, 3)[:-1])
        with pytest.raises(SystemExit, match="units missing"):
            _load_shards(tmp_path, "full")

    def test_the_same_work_done_twice_fails(self, tmp_path: Path) -> None:
        for i in (1, 2, 3):
            _write(tmp_path, i, 3)
        _write(tmp_path, 2, 3, done=_shard(FULL, 1, 3))
        with pytest.raises(SystemExit, match="done more than once"):
            _load_shards(tmp_path, "full")

    def test_results_from_a_different_run_fail(self, tmp_path: Path) -> None:
        for i in (1, 2, 3):
            _write(tmp_path, i, 3)
        with pytest.raises(SystemExit, match="same smoke run"):
            _load_shards(tmp_path, "smoke")

    def test_shards_planned_differently_fail(self, tmp_path: Path) -> None:
        for i in (1, 2, 3):
            _write(tmp_path, i, 3)
        _write(tmp_path, 3, 3, expected=FULL[:-1])
        with pytest.raises(SystemExit, match="same full run"):
            _load_shards(tmp_path, "full")
