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
from typing import Any

# Load .env before any HF/torch imports
_env_path = Path(__file__).resolve().parents[2] / ".env"
if _env_path.exists():
    for line in _env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip())

import chromadb  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from myelin.config import MyelinSettings  # noqa: E402
from myelin.models import MemoryMetadata  # noqa: E402
from myelin.recall.reranker import Neocortex  # noqa: E402
from myelin.store.consolidation import extract_entities  # noqa: E402
from myelin.store.hippocampus import Hippocampus  # noqa: E402
from myelin.store.neocortex import SemanticNetwork  # noqa: E402

from .cache import CachedEmbedder, cached_embedder  # noqa: E402


class _ThreadSafeEmbedder:
    """Wrap an embedder so only one thread encodes at a time.

    PyTorch CPU inference spawns OpenMP threads internally;
    concurrent encode() calls from a ThreadPoolExecutor cause
    thread-explosion and deadlocks.
    """

    def __init__(self, model: Any) -> None:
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


def store_sessions(hc: Hippocampus, instance: Instance) -> None:
    """Store every session of *instance* the way a user's memories are stored.

    A session's id is its scope and its date a tag.
    """
    session_ids = instance["haystack_session_ids"]
    dates = instance["haystack_dates"]
    for i, session in enumerate(instance["haystack_sessions"]):
        metadata = MemoryMetadata(
            scope=f"session_{session_ids[i]}",
            tags=[dates[i]] if i < len(dates) else [],
        )
        hc.store(flatten_session(session), metadata)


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
    and retrieval metadata for analysis.  *embedder* is the embedding model,
    or the model behind its cache (``cache.cached_embedder``): the sessions
    go through ``store()`` either way.
    """
    cfg = MyelinSettings(data_dir=data_dir)
    hc = _new_store(instance, cfg, embedder, client, reranker)
    try:
        store_sessions(hc, instance)
        return _answer(hc, instance, n_results)
    finally:
        # Or the next instance's store is slower: see ChromaStore.close.
        hc.close()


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

    run_one, cache = _runner(data_file, n_results, workers)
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
    if cache:
        print(
            f"Embedding cache: {cache.hits} texts from the cache, "
            f"{cache.misses} embedded during the run."
        )
    print(f"Average top retrieval score: {avg_score:.4f}")
    print(f"Output: {output_path}")


def _runner(
    data_file: str, n_results: int, workers: int
) -> tuple[RunOne, CachedEmbedder | None]:
    """Load what every instance shares.

    Returns the function that runs one instance, and the embedding cache when
    the run has one.
    """
    cfg = MyelinSettings()
    # Load embedder once, share across all instances; the vectors that were
    # computed beforehand (cache.py) stand in front of it when they are there.
    model = SentenceTransformer(cfg.embedding_model)
    cache = cached_embedder(data_file, model, cfg.embedding_model)
    if cache is None:
        print("No embedding cache found — using live encoding.", flush=True)
    # Wrap in a lock for thread safety when workers > 1.
    embedder: Any = cache or model
    if workers > 1:
        embedder = _ThreadSafeEmbedder(embedder)

    # Dummy data_dir — EphemeralClient ignores it, but MyelinSettings needs one
    dummy_dir = Path("/tmp/myelin_bench")

    # Single shared chromadb client — avoids deadlocks from concurrent
    # EphemeralClient creation (chromadb Rust bindings aren't thread-safe).
    shared_client: Any = chromadb.EphemeralClient()

    # Load cross-encoder for neocortical re-ranking
    shared_reranker: Neocortex | None = None
    if cfg.neocortex_rerank:
        print("Loading cross-encoder for neocortical re-ranking...", flush=True)
        shared_reranker = Neocortex(model_name=cfg.cross_encoder_model)

    def run_one(inst: Instance) -> dict[str, Any]:
        return run_instance(
            inst,
            dummy_dir,
            n_results,
            embedder=embedder,
            client=shared_client,
            reranker=shared_reranker,
        )

    return run_one, cache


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
