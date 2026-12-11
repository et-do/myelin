"""The LongMemEval runner's embedding cache: what it keeps, when it is refused."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benchmarks.longmemeval import cache, run


class _Model:
    """Stands in for the embedding model: a vector that depends on the text."""

    def __init__(self, name: str) -> None:
        self.name = name

    def encode(self, texts: list[str], **_: Any) -> np.ndarray[Any, Any]:
        return np.array(
            [[len(t) % 13, len(t) % 7, t.count(" ") % 5, 1.0] for t in texts],
            dtype=np.float32,
        )


def _session(topic: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": f"Tell me about {topic} and why it matters."},
        {
            "role": "assistant",
            "content": f"{topic.capitalize()} matters because the team relies "
            f"on it every week, and it was reviewed in the last planning round.",
        },
    ]


@pytest.fixture()
def data_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data file of two questions that share a session, with its cache built."""
    monkeypatch.setattr(cache, "SentenceTransformer", _Model)
    (tmp_path / "data").mkdir()
    path = tmp_path / "data" / "tiny.json"
    path.write_text(
        json.dumps(
            [
                {
                    "haystack_session_ids": ["s1", "s2"],
                    "haystack_sessions": [_session("the deploy"), _session("backups")],
                },
                {
                    "haystack_session_ids": ["s2", "s3"],
                    "haystack_sessions": [_session("backups"), _session("on-call")],
                },
            ]
        )
    )
    cache.build_cache(str(path))
    return path


def test_the_cache_keeps_each_session_once_with_its_summary(data_file: Path) -> None:
    loaded = run.load_cache(str(data_file))

    assert loaded is not None
    embeddings, gist_embeddings, index = loaded
    assert sorted(index["sessions"]) == ["s1", "s2", "s3"]
    assert len(index["gists"]) == gist_embeddings.shape[0] == 3
    assert embeddings.shape[0] == index["total_chunks"]
    for entry in index["sessions"].values():
        start, end = entry["chunk_range"]
        assert 0 <= start < end <= embeddings.shape[0]
        assert isinstance(index["gists"][entry["gist_idx"]], str)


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
