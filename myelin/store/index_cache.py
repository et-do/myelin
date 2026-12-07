"""Room for both of a store's vector indexes in ChromaDB's cache.

ChromaDB keeps the vector index of every collection it has open in a cache
and sizes that cache from the number of files the process may have open:
the limit divided by five, because an index is five files.  The cache is
split into 64 shards, each holding its share of the entries.

A store has two collections, memories and summaries.  With a limit below 640
a shard holds one index or none, and when the two indexes land in the same
shard (which depends on their ids, so it is fixed per data directory) each
write to one pushes the other out.  An index that is pushed out before
ChromaDB has saved it, which it only does after a thousand writes, is gone
from memory: the next search fails with "Error creating hnsw segment reader:
Nothing found on disk", or, once the index has been saved, misses what was
added since.

Windows gives every process a limit of 512 and macOS starts processes with
256, so about one data directory in forty was affected on both (measured
with ChromaDB 1.5.9: 7 of 250 new directories at 512, 5 of 250 at 256, none
at 640 and above).  Linux usually starts with 1024.
"""

from __future__ import annotations

import logging
import sys

logger = logging.getLogger(__name__)

# Below this ChromaDB's cache has fewer than two entries per shard.
_NEEDED = 640


def make_room() -> None:
    """Raise the limit ChromaDB reads, if it is too low for two indexes.

    ChromaDB reads the limit when it opens its first client on a directory,
    so this has to run before that.  Calling it again does nothing.
    """
    if sys.platform == "win32":
        import ctypes

        # The C runtime ChromaDB asks.  Its ceiling is 2048.
        # The underscores are the C runtime's own names for these functions.
        runtime = ctypes.windll.msvcrt
        if runtime._getmaxstdio() < 2048:  # noqa: SLF001
            runtime._setmaxstdio(2048)  # noqa: SLF001
        limit = int(runtime._getmaxstdio())  # noqa: SLF001
    else:
        import resource

        limit, ceiling = resource.getrlimit(resource.RLIMIT_NOFILE)
        wanted = 4096 if ceiling == resource.RLIM_INFINITY else min(4096, ceiling)
        if limit < wanted:
            try:
                resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, ceiling))
                limit = wanted
            except (ValueError, OSError):
                pass
    if limit < _NEEDED:
        logger.warning(
            "this process may open %d files and the limit could not be raised; "
            'below %d a search can fail with "Nothing found on disk"',
            limit,
            _NEEDED,
        )
