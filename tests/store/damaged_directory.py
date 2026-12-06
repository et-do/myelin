"""A data directory with the damage that releases before 0.7.0 could leave.

Those releases let every process on a directory save its own copy of the
vector index over the files.  When a process that had the directory open for
a while saved its copy, the memories other processes had stored since then
lost their vectors: the database still lists them, the index has never heard
of them.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from tests.store.peer_process import open_store, save_index_every


def memory(n: int) -> str:
    """Text that shares no word with any other, so none is taken for a duplicate."""
    return " ".join(f"note{n}word{i}" for i in range(8))


def damage(data_dir: Path) -> list[str]:
    """Store 24 memories in *data_dir* and put an older index back over the files.

    Returns the texts.  The index is the one saved after the first ten, so
    most of the others have no vector.
    """
    save_index_every(data_dir, records=10)
    texts = [memory(n) for n in range(24)]

    store = open_store(data_dir)
    for text in texts[:12]:
        store.store(text)
    store.close()
    indexes = [entry for entry in (data_dir / "chroma").iterdir() if entry.is_dir()]
    older = data_dir.parent / "older-index"
    for index in indexes:
        shutil.copytree(index, older / index.name)

    store = open_store(data_dir)
    for text in texts[12:]:
        store.store(text)
    store.close()
    for index in indexes:
        shutil.rmtree(index)
        shutil.copytree(older / index.name, index)
    return texts
