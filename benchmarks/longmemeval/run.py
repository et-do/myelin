"""Run Myelin against LongMemEval and produce a hypothesis file for evaluation.

Usage:
    uv run python -m benchmarks.longmemeval.run \
        benchmarks/longmemeval/data/longmemeval_oracle.json \
        benchmarks/longmemeval/output/myelin_oracle.jsonl

    # Parallel (4 workers -- ~4x faster):
    uv run python -m benchmarks.longmemeval.run \
        benchmarks/longmemeval/data/longmemeval_oracle.json \
        benchmarks/longmemeval/output/myelin_oracle.jsonl 5 4

The output is a JSONL file with {question_id, hypothesis} per line,
compatible with LongMemEval's evaluate_qa.py script.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from itertools import combinations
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

import chromadb  # noqa: E402
import numpy as np  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from myelin.config import MyelinSettings  # noqa: E402
from myelin.models import MemoryMetadata  # noqa: E402
from myelin.recall.reranker import Neocortex  # noqa: E402
from myelin.store.chunking import chunk  # noqa: E402
from myelin.store.consolidation import extract_entities  # noqa: E402
from myelin.store.hippocampus import Hippocampus  # noqa: E402
from myelin.store.neocortex import SemanticNetwork  # noqa: E402
from myelin.store.prefrontal import classify_memory_type  # noqa: E402
from myelin.store.records import EmbeddedMemory  # noqa: E402

from .cache import probe_digest  # noqa: E402


class _ThreadSafeEmbedder:
    """Wrap a SentenceTransformer so only one thread encodes at a time.

    PyTorch CPU inference spawns OpenMP threads internally;
    concurrent encode() calls from a ThreadPoolExecutor cause
    thread-explosion and deadlocks.
    """

    def __init__(self, model: SentenceTransformer) -> None:
        self._model = model
        self._lock = threading.Lock()

    def encode(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._model.encode(*args, **kwargs)


def flatten_session(session: list[dict[str, Any]]) -> str:
    """Flatten a list of chat turns into a single text block."""
    return "\n".join(f"{turn['role']}: {turn['content']}" for turn in session)


def _parse_question_date(date_str: str) -> datetime | None:
    """Parse a LongMemEval question_date like '2023/05/30 (Tue) 23:40'."""
    try:
        return datetime.strptime(date_str.split("(")[0].strip(), "%Y/%m/%d")
    except (ValueError, IndexError):
        return None


def _build_semantic_network(
    session_texts: list[str],
    cfg: MyelinSettings,
) -> SemanticNetwork:
    """Build a SemanticNetwork from entity co-occurrence across sessions."""
    neo_path = Path(tempfile.mktemp(suffix=".db"))
    neo = SemanticNetwork(db_path=neo_path, cfg=cfg)
    for text in session_texts:
        entities = extract_entities(text)
        for e in entities:
            neo.add_entity(e, entity_type="auto")
        for a, b in combinations(entities, 2):
            neo.add_relationship(a, b, predicate="co_occurs", weight=1.0)
    return neo


Instance = dict[str, Any]


def _new_store(
    instance: Instance,
    cfg: MyelinSettings,
    embedder: SentenceTransformer | None,
    client: Any | None,
    reranker: Neocortex | None,
) -> Hippocampus:
    """An empty store for one instance, with the entity network of its sessions."""
    texts = [flatten_session(session) for session in instance["haystack_sessions"]]
    return Hippocampus(
        cfg=cfg,
        embedder=embedder,
        ephemeral=True,
        client=client,
        reranker=reranker,
        semantic_network=_build_semantic_network(texts, cfg),
    )


def _session_metadata(instance: Instance, i: int, **more: Any) -> MemoryMetadata:
    """What session *i* is stored with: its id as the scope, its date as a tag."""
    dates = instance["haystack_dates"]
    return MemoryMetadata(
        scope=f"session_{instance['haystack_session_ids'][i]}",
        tags=[dates[i]] if i < len(dates) else [],
        **more,
    )


def store_live(hc: Hippocampus, instance: Instance) -> None:
    """Store every session of *instance* the way a user's memories are stored."""
    for i, session in enumerate(instance["haystack_sessions"]):
        hc.store(flatten_session(session), _session_metadata(instance, i))


def _session_id(scope: str | None) -> str:
    """The session a result belongs to: its scope is ``session_<id>``."""
    if scope and scope.startswith("session_"):
        return scope.removeprefix("session_")
    return ""


def _answer(hc: Hippocampus, instance: Instance, n_results: int) -> dict[str, Any]:
    """Recall for the instance's question: the text found and its sessions."""
    results = hc.recall(
        instance["question"],
        n_results=n_results,
        # The question's date, for time-cell temporal boosting.
        reference_date=_parse_question_date(instance.get("question_date", "")),
    )
    if results:
        hypothesis = "\n---\n".join(r.memory.content for r in results)
    else:
        hypothesis = "I don't have information about that."
    return {
        "question_id": instance["question_id"],
        "hypothesis": hypothesis,
        "ranked": [
            {
                "session_id": _session_id(r.memory.metadata.scope),
                "score": round(r.score, 4),
            }
            for r in results
        ],
        "n_stored": hc.count(),
        "n_retrieved": len(results),
        "top_score": round(results[0].score, 4) if results else 0.0,
    }


def run_instance(
    instance: Instance,
    data_dir: Path,
    n_results: int = 5,
    embedder: SentenceTransformer | None = None,
    client: Any | None = None,
    reranker: Neocortex | None = None,
) -> dict[str, Any]:
    """Store all sessions, recall for the question, return raw retrieval.

    Returns dict with question_id, hypothesis (top retrieved text),
    and retrieval metadata for analysis.
    """
    cfg = MyelinSettings(data_dir=data_dir)
    hc = _new_store(instance, cfg, embedder, client, reranker)
    store_live(hc, instance)
    return _answer(hc, instance, n_results)


# ------------------------------------------------------------------
# Cached path — uses pre-computed embeddings from cache.py
# ------------------------------------------------------------------


class Cache(NamedTuple):
    """The vectors ``cache.py`` computed beforehand, and where each belongs."""

    embeddings: np.ndarray[Any, Any]  # one row per chunk
    gist_embeddings: np.ndarray[Any, Any]  # one row per session
    chunk_gist_embeddings: np.ndarray[Any, Any]  # one row per chunk
    index: dict[str, Any]


def _mismatches(index: dict[str, Any], cfg: MyelinSettings) -> list[str]:
    """Why the cache does not describe what the code stores now; empty if it does."""
    mismatches: list[str] = []
    for setting in ("embedding_model", "chunk_max_chars", "chunk_overlap_chars"):
        key = "model" if setting == "embedding_model" else setting
        if index.get(key) != getattr(cfg, setting):
            mismatches.append(
                f"{key}: cache={index.get(key)} vs config={getattr(cfg, setting)}"
            )
    probe = index.get("probe")
    if probe is None:
        mismatches.append("built before the cache kept a check of its own contents")
    elif probe_digest(probe["texts"], cfg) != probe["digest"]:
        mismatches.append(
            "chunking or summarising has changed since: the cached vectors "
            "belong to other chunks and summaries than the code makes now"
        )
    return mismatches


def load_cache(data_file: str) -> Cache | None:
    """Load pre-computed embedding cache for *data_file*, if available."""
    data_path = Path(data_file)
    cache_dir = data_path.parent.parent / "cache"
    stem = data_path.stem
    index_path = cache_dir / f"{stem}_index.json"
    arrays = [
        cache_dir / f"{stem}_{name}.npy"
        for name in ("embeddings", "gists", "chunk_gists")
    ]
    if not index_path.exists():
        return None

    print(f"Loading embedding cache from {cache_dir}/ ...")
    index = json.loads(index_path.read_text())
    mismatches = _mismatches(index, MyelinSettings())
    mismatches += [f"{path.name} is missing" for path in arrays if not path.exists()]
    if mismatches:
        print("WARNING: Cache config mismatch — rebuild with cache.py!")
        for m in mismatches:
            print(f"  {m}")
        print("Falling back to live encoding.")
        return None

    embeddings, gist_embeddings, chunk_gist_embeddings = (
        np.load(path) for path in arrays
    )
    print(
        f"  {embeddings.shape[0]} chunk embeddings, "
        f"{gist_embeddings.shape[0]} gist embeddings"
    )
    return Cache(embeddings, gist_embeddings, chunk_gist_embeddings, index)


def _from_cache(
    cache: Cache, entry: dict[str, Any], segments: list[str], metadata: MemoryMetadata
) -> EmbeddedMemory:
    """One session with the vectors and the summaries the cache holds for it.

    load_cache has checked that the code still makes the same chunks and
    summaries as on the day the vectors were computed.
    """
    start, end = entry["chunk_range"]
    gist = cache.index["gists"][entry["gist_idx"]]
    return EmbeddedMemory(
        segments=segments,
        embeddings=cache.embeddings[start:end].tolist(),
        metadata=metadata,
        summary=gist or "",
        summary_embedding=(
            cache.gist_embeddings[entry["gist_idx"]].tolist() if gist else None
        ),
        segment_summaries=cache.index["chunk_gists"][start:end],
        segment_summary_embeddings=cache.chunk_gist_embeddings[start:end].tolist(),
    )


def store_from_cache(
    hc: Hippocampus, instance: Instance, cache: Cache, cfg: MyelinSettings
) -> None:
    """Store every session of *instance* with the vectors of the cache.

    The store then holds what :func:`store_live` leaves in it (a test compares
    the two), without the embedding and without ``store()``'s duplicate check.
    """
    prepared: list[EmbeddedMemory] = []
    for i, session in enumerate(instance["haystack_sessions"]):
        text = flatten_session(session)
        entry = cache.index["sessions"].get(str(instance["haystack_session_ids"][i]))
        # Re-chunk (fast, deterministic)
        segments = chunk(
            text,
            max_chars=cfg.chunk_max_chars,
            overlap_chars=cfg.chunk_overlap_chars,
        )
        if entry is None or len(segments) != len(range(*entry["chunk_range"])):
            # Not in the cache, or cut differently now: store it live.
            hc.store(text, _session_metadata(instance, i))
            continue
        metadata = _session_metadata(
            instance, i, memory_type=classify_memory_type(text)
        )
        prepared.append(_from_cache(cache, entry, segments, metadata))
    # One bulk load, which skips store()'s embedding and duplicate check.
    hc.load_embedded(prepared)


def run_instance_cached(
    instance: Instance,
    data_dir: Path,
    cache: Cache,
    n_results: int = 5,
    embedder: SentenceTransformer | None = None,
    client: Any | None = None,
    reranker: Neocortex | None = None,
) -> dict[str, Any]:
    """Store sessions using pre-computed embeddings, then recall normally.

    Only the recall query is embedded here.
    """
    cfg = MyelinSettings(data_dir=data_dir)
    hc = _new_store(instance, cfg, embedder, client, reranker)
    store_from_cache(hc, instance, cache, cfg)
    return _answer(hc, instance, n_results)


RunOne = Callable[[Instance], dict[str, Any]]


def main(
    data_file: str, output_file: str, n_results: int = 5, workers: int = 1
) -> None:
    data = json.loads(Path(data_file).read_text())

    # Timestamp output so runs stack: myelin_oracle_20260410_153012.jsonl
    base = Path(output_file)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    output_path = base.parent / f"{base.stem}_{stamp}{base.suffix}"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    run_one = _runner(data_file, n_results, workers)
    if workers <= 1:
        results_log = _run_in_order(data, run_one, output_path)
    else:
        results_log = _run_in_parallel(data, run_one, output_path, workers)

    # Summary
    avg_score = (
        sum(r["top_score"] for r in results_log) / len(results_log)
        if results_log
        else 0
    )
    print(f"\nDone. {len(data)} instances processed.")
    print(f"Average top retrieval score: {avg_score:.4f}")
    print(f"Output: {output_path}")


def _runner(data_file: str, n_results: int, workers: int) -> RunOne:
    """Load what every instance shares and return the function that runs one."""
    # Load embedder once, share across all instances.
    # Wrap in a lock for thread safety when workers > 1.
    raw_embedder = SentenceTransformer(MyelinSettings().embedding_model)
    embedder: Any = _ThreadSafeEmbedder(raw_embedder) if workers > 1 else raw_embedder

    # Dummy data_dir — EphemeralClient ignores it, but MyelinSettings needs one
    dummy_dir = Path("/tmp/myelin_bench")

    # Single shared chromadb client — avoids deadlocks from concurrent
    # EphemeralClient creation (chromadb Rust bindings aren't thread-safe).
    shared_client: Any = chromadb.EphemeralClient()

    # Load cross-encoder for neocortical re-ranking
    cfg = MyelinSettings()
    shared_reranker: Neocortex | None = None
    if cfg.neocortex_rerank:
        print("Loading cross-encoder for neocortical re-ranking...", flush=True)
        shared_reranker = Neocortex(model_name=cfg.cross_encoder_model)

    # Try loading pre-computed embedding cache (built by cache.py)
    cache = load_cache(data_file)
    if not cache:
        print("No embedding cache found — using live encoding.", flush=True)

    def run_one(inst: Instance) -> dict[str, Any]:
        if cache:
            return run_instance_cached(
                inst,
                dummy_dir,
                cache,
                n_results,
                embedder=embedder,
                client=shared_client,
                reranker=shared_reranker,
            )
        return run_instance(
            inst,
            dummy_dir,
            n_results,
            embedder=embedder,
            client=shared_client,
            reranker=shared_reranker,
        )

    return run_one


def _output_line(result: dict[str, Any]) -> str:
    """One instance's answer as a line of the output file."""
    answer = {
        "question_id": result["question_id"],
        "hypothesis": result["hypothesis"],
        "ranked": result["ranked"],
    }
    return json.dumps(answer) + "\n"


def _run_in_order(
    data: list[Instance], run_one: RunOne, output_path: Path
) -> list[dict[str, Any]]:
    """Sequential — simpler, preserves order; each answer is written as it comes."""
    total = len(data)
    results_log: list[dict[str, Any]] = []
    with open(output_path, "w") as f:
        for i, instance in enumerate(data):
            qid = instance["question_id"]
            t0 = time.time()
            result = run_one(instance)
            elapsed = time.time() - t0
            print(
                f"[{i + 1}/{total}] {qid} — "
                f"{result['n_stored']} stored, "
                f"{result['n_retrieved']} retrieved, "
                f"top_score={result['top_score']}, "
                f"{elapsed:.1f}s",
                flush=True,
            )
            f.write(_output_line({**result, "question_id": qid}))
            f.flush()
            results_log.append(result)
    return results_log


def _run_in_parallel(
    data: list[Instance], run_one: RunOne, output_path: Path, workers: int
) -> list[dict[str, Any]]:
    """Parallel — ThreadPoolExecutor (embedder releases GIL during forward).

    The answers are written at the end, in the order of *data*.
    """
    total = len(data)
    print(f"Running with {workers} workers...", flush=True)
    results_map: dict[str, dict[str, Any]] = {}

    t_start = time.time()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_one, inst) for inst in data]
        done_count = 0
        for future in as_completed(futures):
            done_count += 1
            result = future.result()
            results_map[result["question_id"]] = result
            if done_count % 5 == 0 or done_count == total or done_count <= 3:
                elapsed = time.time() - t_start
                rate = done_count / elapsed
                eta = (total - done_count) / rate if rate > 0 else 0
                print(
                    f"  [{done_count}/{total}] "
                    f"{elapsed:.0f}s elapsed, "
                    f"{rate:.1f} q/s, "
                    f"ETA {eta:.0f}s",
                    flush=True,
                )

    # Write in original order
    results_log = []
    with open(output_path, "w") as f:
        for instance in data:
            qid = instance["question_id"]
            result = results_map[qid]
            f.write(_output_line({**result, "question_id": qid}))
            results_log.append(result)
    return results_log


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(
            "Usage: python -m benchmarks.longmemeval.run"
            " <data.json> <output.jsonl> [n_results] [workers]"
        )
        sys.exit(1)
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    w = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    main(sys.argv[1], sys.argv[2], n, w)
