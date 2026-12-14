"""The vectors of the texts a LongMemEval run embeds, kept between runs.

A run stores every session with the real ``store()`` and recalls with the real
pipeline.  Most of its time goes into the embedding model, on texts that are
the same in every run.  ``CachedEmbedder`` stands in front of the model: it
answers from vectors computed beforehand and hands the model a text it does
not hold.  A run from the cache therefore stores what a run without it
stores; a cache can be incomplete, which costs time, but it cannot be wrong.

Usage:
    uv run python -m benchmarks.longmemeval.cache \
        benchmarks/longmemeval/data/longmemeval_s_cleaned.json

Output:
    benchmarks/longmemeval/cache/<stem>_vectors.npy   (N_texts, 384)
    benchmarks/longmemeval/cache/<stem>_keys.npy      (N_texts, 16): the digest
                                                      of each text, same order
    benchmarks/longmemeval/cache/<stem>_meta.json     the model they come from
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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
from myelin.store.redaction import redact  # noqa: E402

Session = list[dict[str, str]]

_KEY_BYTES = 16


def flatten_session(session: list[dict[str, str]]) -> str:
    """Flatten a list of chat turns into a single text block."""
    return "\n".join(f"{turn['role']}: {turn['content']}" for turn in session)


def _key(text: str) -> bytes:
    return hashlib.blake2b(text.encode(), digest_size=_KEY_BYTES).digest()


class CachedEmbedder:
    """Stands in for the embedding model: a known text's vector is looked up.

    ``hits`` and ``misses`` count the texts answered from the cache and the
    texts handed to the model.
    """

    def __init__(
        self, model: Any, keys: np.ndarray[Any, Any], vectors: np.ndarray[Any, Any]
    ) -> None:
        self._model = model
        self._vectors = vectors
        self._rows = {key.tobytes(): row for row, key in enumerate(keys)}
        self.hits = 0
        self.misses = 0

    def encode(self, sentences: str | Sequence[str], **kwargs: Any) -> Any:
        """What the model's ``encode`` returns for the same argument."""
        single = isinstance(sentences, str)
        texts = [sentences] if single else list(sentences)
        rows = [self._rows.get(_key(text)) for text in texts]
        known = [i for i, row in enumerate(rows) if row is not None]
        unknown = [i for i, row in enumerate(rows) if row is None]
        vectors = np.empty((len(texts), self._vectors.shape[1]), dtype=np.float32)
        vectors[known] = self._vectors[[rows[i] for i in known]]
        if unknown:
            vectors[unknown] = self._model.encode([texts[i] for i in unknown], **kwargs)
        self.hits += len(known)
        self.misses += len(unknown)
        return vectors[0] if single else vectors


def _paths(data_file: str) -> tuple[Path, Path, Path]:
    """Where the cache of *data_file* is: its vectors, their keys, the note."""
    data_path = Path(data_file)
    cache_dir = data_path.parent.parent / "cache"
    stem = data_path.stem
    return (
        cache_dir / f"{stem}_vectors.npy",
        cache_dir / f"{stem}_keys.npy",
        cache_dir / f"{stem}_meta.json",
    )


def cached_embedder(
    data_file: str, model: Any, model_name: str
) -> CachedEmbedder | None:
    """*model* with the cache of *data_file* in front of it.

    None when there is no cache, or when its vectors are another model's.
    """
    vectors_path, keys_path, meta_path = _paths(data_file)
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    if meta.get("model") != model_name:
        print(
            f"WARNING: the embedding cache holds vectors of {meta.get('model')}, "
            f"not of {model_name}; build it again with cache.py."
        )
        return None
    keys = np.load(keys_path)
    print(f"Embedding cache: {len(keys)} texts from {meta_path.parent}/")
    return CachedEmbedder(model, keys, np.load(vectors_path))


def texts_of(session_text: str, cfg: MyelinSettings) -> list[str]:
    """Every text ``store()`` hands the embedding model for one session.

    The session as it is stored (credentials blanked out), which the duplicate
    check embeds whole, and its summary; for a session of several chunks also
    each chunk and each chunk's summary.  A text that is missing here is
    embedded during the run, which is slower and nothing else; a test stores
    sessions from a cache built with this and fails if the model is asked.
    """
    content = session_text
    if cfg.secret_scan != "off":
        content, _ = redact(content)
    segments = chunk(
        content, max_chars=cfg.chunk_max_chars, overlap_chars=cfg.chunk_overlap_chars
    )
    texts = [content, summarise(content)]
    if len(segments) > 1:
        texts += segments
        texts += [summarise(segment) for segment in segments]
    return [text for text in texts if text and text.strip()]


def _unique_sessions(data: list[dict[str, Any]]) -> dict[str, Session]:
    """Every session of *data* once, by its id, in the order they first appear."""
    unique_sessions: dict[str, Session] = {}
    for inst in data:
        for sid, sess in zip(inst["haystack_session_ids"], inst["haystack_sessions"]):
            if sid not in unique_sessions:
                unique_sessions[sid] = sess
    return unique_sessions


def collect_texts(data: list[dict[str, Any]], cfg: MyelinSettings) -> dict[bytes, str]:
    """Each text a run over *data* embeds, once, by its key."""
    texts: dict[bytes, str] = {}
    sessions = _unique_sessions(data)
    print(f"Unique sessions: {len(sessions)}")
    t0 = time.time()
    for i, session in enumerate(sessions.values()):
        for text in texts_of(flatten_session(session), cfg):
            texts.setdefault(_key(text), text)
        if (i + 1) % 1000 == 0 or i + 1 == len(sessions):
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (len(sessions) - i - 1)
            print(
                f"  Read {i + 1}/{len(sessions)} sessions ({len(texts)} texts) "
                f"— {elapsed:.0f}s, ETA {eta:.0f}s",
                flush=True,
            )
    # The question is embedded once, when it is recalled.
    for inst in data:
        if inst.get("question"):
            texts.setdefault(_key(inst["question"]), inst["question"])
    return texts


def save(
    data_file: str, model_name: str, keys: list[bytes], vectors: np.ndarray[Any, Any]
) -> Path:
    """Write the cache of *data_file*; returns the path of its note."""
    vectors_path, keys_path, meta_path = _paths(data_file)
    vectors_path.parent.mkdir(exist_ok=True)
    np.save(vectors_path, np.asarray(vectors, dtype=np.float32))
    np.save(
        keys_path, np.frombuffer(b"".join(keys), dtype=np.uint8).reshape(-1, _KEY_BYTES)
    )
    # Last, so a build that was interrupted leaves no cache behind.
    meta_path.write_text(json.dumps({"model": model_name, "texts": len(keys)}))
    megabytes = vectors_path.stat().st_size / 1024 / 1024
    print(
        f"\nCache saved to {vectors_path.parent}/: "
        f"{len(keys)} texts, {megabytes:.1f} MB of vectors"
    )
    return meta_path


def build_cache(data_file: str) -> Path:
    """Embed every text a run over *data_file* embeds and keep the vectors.

    Returns the path of the cache's note.
    """
    data = json.loads(Path(data_file).read_text())
    cfg = MyelinSettings()
    texts = collect_texts(data, cfg)

    model = SentenceTransformer(cfg.embedding_model)
    t0 = time.time()
    print(f"Encoding {len(texts)} texts...")
    vectors = model.encode(list(texts.values()), show_progress_bar=True, batch_size=256)
    print(f"  {len(texts)} texts in {time.time() - t0:.1f}s")
    return save(data_file, cfg.embedding_model, list(texts), vectors)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(
            "Usage: python -m benchmarks.longmemeval.cache <data.json>\n"
            "Example: python -m benchmarks.longmemeval.cache "
            "benchmarks/longmemeval/data/longmemeval_s_cleaned.json"
        )
        sys.exit(1)
    build_cache(sys.argv[1])
