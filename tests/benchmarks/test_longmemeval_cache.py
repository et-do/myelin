"""The LongMemEval runner's embedding cache: vectors looked up, nothing else changed.

A run from the cache has to measure the store a user gets.  The cache stands
in front of the embedding model and the sessions go through ``store()`` as
always, so these check the lookup, and that the builder embeds beforehand
every text ``store()`` asks for.
"""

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

MODEL = MyelinSettings().embedding_model


class Recording(WordHashEmbedder):
    """The stand-in model, noting every text it is asked to embed."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[str] = []

    def encode(self, sentences: Any, **kwargs: Any) -> Any:
        self.asked += [sentences] if isinstance(sentences, str) else list(sentences)
        return super().encode(sentences, **kwargs)


def _session(*turns: str) -> list[dict[str, str]]:
    return [
        {"role": "assistant" if n % 2 else "user", "content": turn}
        for n, turn in enumerate(turns)
    ]


# One session long enough for several chunks, two that fit in one, and one
# with a password that store() blanks out before it embeds anything.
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
DATABASE = _session(
    "Where does the reporting job read from?",
    "From postgres://reports:tr0ub4dor-horse@db.internal/warehouse, every night.",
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
    """A data file of two questions that share a session, with its cache built.

    The first question's haystack holds the same conversation twice, under
    two ids: ``store()`` keeps one and turns the other down as a duplicate.
    """
    monkeypatch.setattr(cache, "SentenceTransformer", lambda name: WordHashEmbedder())
    (tmp_path / "data").mkdir()
    path = tmp_path / "data" / "tiny.json"
    path.write_text(
        json.dumps(
            [
                _instance("q1", s1=FAILOVER, s2=COFFEE, s4=COFFEE, s5=DATABASE),
                _instance("q2", s2=COFFEE, s3=ONCALL),
            ]
        )
    )
    cache.build_cache(str(path))
    return path


def _instances(data_file: Path) -> list[dict[str, Any]]:
    loaded: list[dict[str, Any]] = json.loads(data_file.read_text())
    return loaded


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


def test_a_store_filled_through_the_cache_holds_what_a_live_one_holds(
    data_file: Path,
) -> None:
    """Otherwise a run from the cache measures another store than a user has."""
    instance = _instances(data_file)[0]
    embedder = cache.cached_embedder(str(data_file), WordHashEmbedder(), MODEL)
    assert embedder is not None
    live = Hippocampus(ephemeral=True, embedder=WordHashEmbedder())
    cached = Hippocampus(ephemeral=True, embedder=embedder)

    run.store_sessions(live, instance)
    run.store_sessions(cached, instance)

    ours, theirs = cached.dump(vectors=True), live.dump(vectors=True)
    texts = [record["content"] for record in theirs["memories"]]
    assert len(texts) > 3  # the long session is in several chunks
    assert sum("coffee machine" in text for text in texts) == 1  # the duplicate
    assert any("[REDACTED:" in text for text in texts)
    assert len(theirs["summaries"]) > len(texts)  # one a chunk, one a session
    for kind in ("memories", "summaries"):
        assert _comparable(ours[kind]) == _comparable(theirs[kind])
        assert np.allclose(_vectors(ours[kind]), _vectors(theirs[kind]), atol=1e-6)


def test_the_cache_holds_every_text_a_run_embeds(data_file: Path) -> None:
    """The builder knows what ``store()`` embeds; a text it misses costs time."""
    model = Recording()
    embedder = cache.cached_embedder(str(data_file), model, MODEL)
    assert embedder is not None

    for instance in _instances(data_file):
        store = Hippocampus(ephemeral=True, embedder=embedder)
        run.store_sessions(store, instance)
        embedder.encode(instance["question"])

    assert model.asked == []
    assert embedder.misses == 0
    assert embedder.hits > 10


def test_a_text_the_cache_lacks_goes_to_the_model(data_file: Path) -> None:
    model = Recording()
    embedder = cache.cached_embedder(str(data_file), model, MODEL)
    assert embedder is not None
    known, new = "Which step moves replica 12?", "Nobody has asked this before"

    both = embedder.encode([new, known])
    one = embedder.encode(new)

    assert model.asked == [new, new]
    assert (embedder.hits, embedder.misses) == (1, 2)
    plain = WordHashEmbedder()
    assert np.allclose(both, plain.encode([new, known]))
    assert np.allclose(one, plain.encode(new))
    assert one.shape == plain.encode(new).shape


def test_each_text_is_kept_once(data_file: Path) -> None:
    """The two questions share a session, and one haystack holds one twice."""
    cache_dir = data_file.parent.parent / "cache"
    keys = np.load(cache_dir / "tiny_keys.npy")
    vectors = np.load(cache_dir / "tiny_vectors.npy")
    meta = json.loads((cache_dir / "tiny_meta.json").read_text())

    assert len({key.tobytes() for key in keys}) == len(keys) == len(vectors)
    assert meta == {"model": MODEL, "texts": len(keys)}


def test_a_cache_of_another_model_is_refused(
    data_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its vectors would be compared with the ones the other model makes."""
    assert cache.cached_embedder(str(data_file), WordHashEmbedder(), "other") is None
    assert "build it again" in capsys.readouterr().out


def test_no_cache_means_none(tmp_path: Path) -> None:
    missing = str(tmp_path / "data" / "missing.json")

    assert cache.cached_embedder(missing, WordHashEmbedder(), MODEL) is None
