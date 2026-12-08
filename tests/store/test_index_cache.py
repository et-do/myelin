"""ChromaDB's cache of vector indexes has room for both of a store's collections.

ChromaDB sizes the cache from the number of files the process may have open
(see ``myelin/store/index_cache.py``).  Windows allows 512 and macOS starts
processes with 256, which leaves one entry per shard of the cache or none.
On about one data directory in forty the two indexes then pushed each other
out, and the second operation on a new directory failed with "Error creating
hnsw segment reader: Nothing found on disk".
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).parents[2]

# A process as the operating system starts it on macOS (256 files); Windows
# has its 512 without being asked.  It then opens a store and stores twice.
_A_NEW_STORE = """
import sys

if sys.platform != "win32":
    import resource

    _, ceiling = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, ceiling))

from pathlib import Path

from tests.store.peer_process import open_store

store = open_store(Path(sys.argv[1]))
store.store("The office coffee machine is descaled on the first Friday of each month")
store.store("The deploy key for the staging cluster is rotated every 30 days")
print(store._chroma._client._server.hnsw_cache_size)
"""

_SHARDS = 64  # of ChromaDB's cache (rust/cache/src/foyer.rs, default_shards)


def test_a_shard_of_chromadbs_cache_holds_both_indexes(tmp_path: Path) -> None:
    ran = subprocess.run(
        [sys.executable, "-c", _A_NEW_STORE, str(tmp_path / "data")],
        capture_output=True,
        text=True,
        cwd=_REPO,
        check=False,
    )
    assert ran.returncode == 0, ran.stderr[-600:]

    cache_size = int(ran.stdout.split()[-1])

    assert cache_size // _SHARDS >= 2
