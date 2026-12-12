"""Errors that reach the user, defined apart from the code that raises them.

The CLI and the MCP server name them without loading the store (which loads
the embedding stack).
"""

from __future__ import annotations

from .lock import DataDirLockedError


class DamagedIndexError(RuntimeError):
    """Stored memories have no vector in the index; ``myelin reindex`` fixes it."""


# Errors whose text tells the user what to do.  The MCP server and the command
# line pass that text on as it is; any other exception is a bug and is
# reported as one.
ACTIONABLE = (DamagedIndexError, DataDirLockedError)
