"""A second process with its own store on a data directory.

Run as ``python -m tests.store.peer_process <data_dir>``.  It opens the
store, prints ``ready``, then reads one JSON command per line on stdin and
answers each with one JSON line.  To the store under test this is what
another editor's server is: a process that opened the directory earlier and
keeps it open.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import chromadb
import numpy as np

from myelin.config import MyelinSettings
from myelin.store.hippocampus import Hippocampus

_DIMENSIONS = 256


class WordHashEmbedder:
    """Stands in for the embedding model: texts that share words are close.

    Loading the real model would cost each process several seconds and adds
    nothing to what these tests are about.
    """

    def __init__(self, dimensions: int = _DIMENSIONS) -> None:
        self._dimensions = dimensions

    def encode(self, sentences: Any, **_: Any) -> Any:
        single = isinstance(sentences, str)
        texts = [sentences] if single else list(sentences)
        vectors = np.zeros((len(texts), self._dimensions), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                digest = hashlib.sha256(word.encode()).digest()
                vectors[row, int.from_bytes(digest[:4], "big") % self._dimensions] += 1
            vectors[row] /= np.linalg.norm(vectors[row]) or 1.0
        return vectors[0] if single else vectors


def open_store(data_dir: Path) -> Hippocampus:
    return Hippocampus(
        cfg=MyelinSettings(data_dir=data_dir), embedder=WordHashEmbedder()
    )


def save_index_every(data_dir: Path, records: int) -> None:
    """Create the collections so ChromaDB saves its index every *records* writes.

    The default is every 1000, which would make a test of what happens at
    that point write thousands of memories.
    """
    cfg = MyelinSettings(data_dir=data_dir)
    cfg.ensure_dirs()
    client = chromadb.PersistentClient(path=str(data_dir / "chroma"))
    hnsw = {"space": "cosine", "sync_threshold": records, "batch_size": records // 2}
    client.create_collection(
        "memories",
        metadata={"embedding_model": cfg.embedding_model},
        configuration={"hnsw": hnsw},
    )
    client.create_collection("summaries", configuration={"hnsw": hnsw})
    client.close()


def unreadable_vectors(store: Hippocampus) -> int:
    """How many stored records have no vector that can be read back."""
    collection = store._collection
    unreadable = 0
    for record_id in collection.get(include=[])["ids"]:
        try:
            found = collection.get(ids=[record_id], include=["embeddings"])
            unreadable += len(found["embeddings"]) != 1
        except Exception:
            unreadable += 1
    return unreadable


def main() -> None:
    store = open_store(Path(sys.argv[1]))
    reloads = 0
    release_client = store._release_client

    def count_reload() -> None:
        nonlocal reloads
        reloads += 1
        release_client()

    store._release_client = count_reload  # type: ignore[method-assign]

    print("ready", flush=True)
    for line in sys.stdin:
        command = json.loads(line)
        answer: dict[str, Any]
        try:
            match command["do"]:
                case "store":
                    memory = store.store(command["text"])
                    answer = {"id": memory.id if memory else None}
                case "recall":
                    results = store.recall(command["query"], n_results=3)
                    answer = {"found": [r.memory.content for r in results]}
                case "forget":
                    answer = {"forgotten": store.forget(command["id"])}
                case "count":
                    answer = {"count": store.count()}
                case "unreadable":
                    answer = {"unreadable": unreadable_vectors(store)}
                case other:
                    answer = {"error": f"unknown command {other!r}"}
        except Exception as exc:
            answer = {"error": f"{type(exc).__name__}: {exc}"}
        answer["reloads"] = reloads
        print(json.dumps(answer), flush=True)


if __name__ == "__main__":
    main()
