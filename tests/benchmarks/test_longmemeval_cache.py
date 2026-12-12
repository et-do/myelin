"""The LongMemEval runner's embedding cache: what it keeps, when it is refused."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benchmarks.longmemeval import cache, run
from myelin.config import MyelinSettings
from myelin.store.hippocampus import Hippocampus
from tests.store.peer_process import WordHashEmbedder


def _session(*turns: str) -> list[dict[str, str]]:
    return [
        {"role": "assistant" if n % 2 else "user", "content": turn}
        for n, turn in enumerate(turns)
    ]


# One session long enough for several chunks and two that fit in one.
FAILOVER = _session(
    *(
        f"Step {n} of the failover runbook moves replica {n} to the standby region."
        for n in range(60)
    )
)
COFFEE = _session(
    "When is the office coffee machine descaled?",
    "On the first Friday of each month, before the kitchen opens.",
)
ONCALL = _session(
    "Who carries the pager this week?",
    "The rotation changes every Monday at ten; Priya has it until then.",
)


def _instance(question_id: str, **sessions: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "question_id": question_id,
        "question": "Which step moves replica 12?",
        "question_date": "2026/11/06 (Fri) 09:00",
        "haystack_session_ids": list(sessions),
        "haystack_dates": ["2026/11/02 (Mon) 10:00"] * len(sessions),
        "haystack_sessions": list(sessions.values()),
    }


@pytest.fixture()
def data_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data file of two questions that share a session, with its cache built."""
    monkeypatch.setattr(cache, "SentenceTransformer", lambda name: WordHashEmbedder())
    (tmp_path / "data").mkdir()
    path = tmp_path / "data" / "tiny.json"
    path.write_text(
        json.dumps(
            [
                _instance("q1", s1=FAILOVER, s2=COFFEE),
                _instance("q2", s2=COFFEE, s3=ONCALL),
            ]
        )
    )
    cache.build_cache(str(path))
    return path


def test_the_cache_keeps_each_session_once_with_its_summaries(data_file: Path) -> None:
    loaded = run.load_cache(str(data_file))

    assert loaded is not None
    index = loaded.index
    assert sorted(index["sessions"]) == ["s1", "s2", "s3"]
    assert len(index["gists"]) == loaded.gist_embeddings.shape[0] == 3
    chunks = loaded.embeddings.shape[0]
    assert chunks == index["total_chunks"] > 3  # s1 is cut into several
    assert len(index["chunk_gists"]) == loaded.chunk_gist_embeddings.shape[0] == chunks
    for entry in index["sessions"].values():
        start, end = entry["chunk_range"]
        assert 0 <= start < end <= chunks
        assert isinstance(index["gists"][entry["gist_idx"]], str)


def _comparable(records: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Records as text and metadata, without what differs between two stores."""
    own = {"created_at", "last_accessed", "parent_id"}
    return sorted(
        (
            record["content"],
            json.dumps(
                {k: v for k, v in record["metadata"].items() if k not in own},
                sort_keys=True,
            ),
        )
        for record in records
    )


def _vectors(records: list[dict[str, Any]]) -> np.ndarray[Any, Any]:
    return np.array(
        [r["vector"] for r in sorted(records, key=lambda r: str(r["content"]))]
    )


def test_a_store_filled_from_the_cache_holds_what_a_live_one_holds(
    data_file: Path, tmp_settings: MyelinSettings
) -> None:
    """Otherwise a run from the cache measures another store than a user has."""
    loaded = run.load_cache(str(data_file))
    assert loaded is not None
    instance = json.loads(data_file.read_text())[0]
    live = Hippocampus(ephemeral=True, embedder=WordHashEmbedder())
    cached = Hippocampus(ephemeral=True, embedder=WordHashEmbedder())

    run.store_live(live, instance)
    run.store_from_cache(cached, instance, loaded, tmp_settings)

    ours, theirs = cached.dump(vectors=True), live.dump(vectors=True)
    assert len(theirs["memories"]) > 2  # the long session is in several chunks
    assert len(theirs["summaries"]) > len(instance["haystack_sessions"])
    for kind in ("memories", "summaries"):
        assert _comparable(ours[kind]) == _comparable(theirs[kind])
        assert np.allclose(_vectors(ours[kind]), _vectors(theirs[kind]), atol=1e-6)


def test_a_cache_is_refused_once_summaries_come_out_differently(
    data_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Its vectors belong to the old summaries, not to what is stored now."""
    monkeypatch.setattr(cache, "summarise", lambda text: "another summary")

    assert run.load_cache(str(data_file)) is None
    assert "chunking or summarising has changed" in capsys.readouterr().out


def test_a_cache_is_refused_once_chunks_come_out_differently(
    data_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache, "chunk", lambda text, **_: [text[:10], text[10:]])

    assert run.load_cache(str(data_file)) is None


def test_a_cache_from_before_the_check_is_refused(
    data_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index_path = data_file.parent.parent / "cache" / "tiny_index.json"
    index = json.loads(index_path.read_text())
    del index["probe"]
    index_path.write_text(json.dumps(index))

    assert run.load_cache(str(data_file)) is None
    assert "rebuild" in capsys.readouterr().out


def test_no_cache_means_none(tmp_path: Path) -> None:
    assert run.load_cache(str(tmp_path / "data" / "missing.json")) is None
