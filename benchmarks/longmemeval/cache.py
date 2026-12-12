"""Pre-compute embeddings for LongMemEval benchmark data.

Embeds all unique sessions once and saves to disk.  Subsequent
benchmark runs load cached embeddings instead of re-encoding,
cutting run time from hours to under an hour.

Usage:
    uv run python -m benchmarks.longmemeval.cache \
        benchmarks/longmemeval/data/longmemeval_s_cleaned.json

Output:
    benchmarks/longmemeval/cache/<stem>_embeddings.npy   (N_chunks, 384)
    benchmarks/longmemeval/cache/<stem>_gists.npy        (N_sessions, 384)
    benchmarks/longmemeval/cache/<stem>_chunk_gists.npy  (N_chunks, 384)
    benchmarks/longmemeval/cache/<stem>_index.json       session -> chunk range,
                                                         and the summary texts

A store keeps, for a session of several chunks, a summary of the session and
one of each chunk; the cache holds the vectors of all three.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

# Load .env before any HF/torch imports
_env_path = Path(__file__).resolve().parents[2] / ".env"
if _env_path.exists():
    for line in _env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip())

import numpy as np  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from myelin.config import MyelinSettings  # noqa: E402
from myelin.store.chunking import chunk  # noqa: E402
from myelin.store.perirhinal import summarise  # noqa: E402


def flatten_session(session: list[dict[str, str]]) -> str:
    """Flatten a list of chat turns into a single text block."""
    return "\n".join(f"{turn['role']}: {turn['content']}" for turn in session)


Session = list[dict[str, str]]

# Sessions kept in the cache as text, to tell later whether the code still
# cuts and summarises them the way it did when their vectors were computed.
_PROBE_SESSIONS = 20


def _cut(text: str, cfg: MyelinSettings) -> tuple[list[str], str, list[str]]:
    """What a store makes of a session: its chunks, its summary, each chunk's."""
    segments = chunk(
        text, max_chars=cfg.chunk_max_chars, overlap_chars=cfg.chunk_overlap_chars
    )
    return segments, summarise(text) or "", [summarise(s) or "" for s in segments]


def probe_digest(texts: list[str], cfg: MyelinSettings) -> str:
    """A digest of the chunks and summaries the current code makes of *texts*.

    The cached vectors belong to the chunks and summaries of the day the
    cache was built.  When chunking or summarising changes, this digest
    changes with it, and the cache no longer describes what the code stores.
    """
    made = [_cut(text, cfg) for text in texts]
    return hashlib.sha256(json.dumps(made).encode()).hexdigest()


def _unique_sessions(data: list[dict[str, Any]]) -> dict[str, Session]:
    """Every session of *data* once, by its id, in the order they first appear."""
    unique_sessions: dict[str, Session] = {}
    for inst in data:
        for sid, sess in zip(inst["haystack_session_ids"], inst["haystack_sessions"]):
            if sid not in unique_sessions:
                unique_sessions[sid] = sess
    return unique_sessions


class Texts(NamedTuple):
    """Every text that gets a vector, and where each session's are."""

    chunks: list[str]  # the chunks of every session, one session after another
    chunk_gists: list[str]  # the summary of each chunk; "" when it has none
    gists: list[str]  # the summary of each session; "" when it has none
    # session id -> {"chunk_range": [start, end], "gist_idx": n}
    index: dict[str, dict[str, object]]


def chunk_sessions(unique_sessions: dict[str, Session], cfg: MyelinSettings) -> Texts:
    """Flatten, chunk and summarise every session."""
    texts = Texts([], [], [], {})
    n_sess = len(unique_sessions)
    t_chunk = time.time()
    for i, (sid, sess) in enumerate(unique_sessions.items()):
        segments, gist, of_segments = _cut(flatten_session(sess), cfg)
        start = len(texts.chunks)
        texts.chunks.extend(segments)
        texts.chunk_gists.extend(of_segments)
        texts.gists.append(gist)
        texts.index[sid] = {
            "chunk_range": [start, len(texts.chunks)],
            "gist_idx": len(texts.gists) - 1,
        }
        if (i + 1) % 1000 == 0 or i + 1 == n_sess:
            elapsed = time.time() - t_chunk
            rate = (i + 1) / elapsed
            eta = (n_sess - i - 1) / rate if rate > 0 else 0
            print(
                f"  Chunked {i + 1}/{n_sess} ({len(texts.chunks)} chunks) "
                f"— {elapsed:.0f}s, ETA {eta:.0f}s",
                flush=True,
            )
    return texts


def encode(model: Any, texts: list[str], what: str) -> np.ndarray[Any, Any]:
    """One vector per text, in order; a text that is empty gets zeros."""
    t0 = time.time()
    print(f"Encoding {what}...")
    filled = [(i, text) for i, text in enumerate(texts) if text]
    vectors = np.asarray(
        model.encode(
            [text for _, text in filled], show_progress_bar=True, batch_size=256
        )
    )
    embeddings = np.zeros((len(texts), vectors.shape[1]), dtype=np.float32)
    embeddings[[i for i, _ in filled]] = vectors
    print(f"  {len(filled)} {what} in {time.time() - t0:.1f}s")
    return embeddings


def save(
    data_path: Path,
    cfg: MyelinSettings,
    unique_sessions: dict[str, Session],
    texts: Texts,
    vectors: dict[str, np.ndarray[Any, Any]],
) -> Path:
    """Write the cache files next to the data; returns the path of the index.

    *vectors* holds one array for each of ``embeddings`` (of the chunks),
    ``gists`` and ``chunk_gists``.
    """
    cache_dir = data_path.parent.parent / "cache"
    cache_dir.mkdir(exist_ok=True)
    stem = data_path.stem
    index_path = cache_dir / f"{stem}_index.json"

    probe = [
        flatten_session(sess)
        for sess in list(unique_sessions.values())[:_PROBE_SESSIONS]
    ]
    print(f"\nCache saved to {cache_dir}/")
    for name in ("embeddings", "gists", "chunk_gists"):
        path = cache_dir / f"{stem}_{name}.npy"
        np.save(path, vectors[name])
        print(f"  {path.name}: {path.stat().st_size / 1024 / 1024:.1f} MB")
    index_path.write_text(
        json.dumps(
            {
                "model": cfg.embedding_model,
                "chunk_max_chars": cfg.chunk_max_chars,
                "chunk_overlap_chars": cfg.chunk_overlap_chars,
                "total_chunks": len(texts.chunks),
                "total_sessions": len(unique_sessions),
                "sessions": texts.index,
                # The summary of each session, at the session's gist_idx, and
                # of each chunk, at the chunk's place: a run reads them here
                # and does not write them again.
                "gists": texts.gists,
                "chunk_gists": texts.chunk_gists,
                "probe": {"texts": probe, "digest": probe_digest(probe, cfg)},
            },
            indent=2,
        )
    )
    print(f"  {index_path.name}")
    return index_path


def build_cache(data_file: str) -> Path:
    """Build an embedding cache for all unique sessions in *data_file*.

    Returns the path to the generated index JSON file.
    """
    data_path = Path(data_file)
    data = json.loads(data_path.read_text())
    cfg = MyelinSettings()

    unique_sessions = _unique_sessions(data)
    print(f"Unique sessions: {len(unique_sessions)}")

    texts = chunk_sessions(unique_sessions, cfg)
    print(f"Total chunks: {len(texts.chunks)}")
    print(f"Gists generated: {len(texts.gists)}")

    model = SentenceTransformer(cfg.embedding_model)
    vectors = {
        "embeddings": encode(model, texts.chunks, "chunks"),
        "gists": encode(model, texts.gists, "gists"),
        "chunk_gists": encode(model, texts.chunk_gists, "chunk gists"),
    }
    return save(data_path, cfg, unique_sessions, texts, vectors)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(
            "Usage: python -m benchmarks.longmemeval.cache <data.json>\n"
            "Example: python -m benchmarks.longmemeval.cache "
            "benchmarks/longmemeval/data/longmemeval_s_cleaned.json"
        )
        sys.exit(1)
    build_cache(sys.argv[1])
