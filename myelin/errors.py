"""Errors that reach the user, defined apart from the code that raises them.

The CLI and the MCP server name them without loading the store (which loads
the embedding stack).
"""

from __future__ import annotations


class DamagedIndexError(RuntimeError):
    """Stored memories have no vector in the index; ``myelin reindex`` fixes it."""
