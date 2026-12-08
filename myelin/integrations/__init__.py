"""Myelin integration adapters — export/import bridges to external tools.

Adding a new integration
------------------------
1. Create ``myelin/integrations/<name>.py`` with a class that subclasses
   :class:`Exporter` and/or :class:`Importer`.
2. Register the class in :data:`EXPORTERS` / :data:`IMPORTERS` below.
3. Add ``myelin <name>-export`` / ``myelin <name>-import`` commands in a
   module of ``myelin/cli/`` (see ``myelin/cli/command.py``).
4. Add tests under ``tests/integrations/``.
"""

from __future__ import annotations

from .base import Exporter, Importer
from .github import GitHubImporter
from .ingest import IngestResult, ingest_directory, ingest_file
from .obsidian import ObsidianExporter, ObsidianImporter
from .sync import SyncRegistry

__all__ = [
    "EXPORTERS",
    "IMPORTERS",
    "Exporter",
    "GitHubImporter",
    "Importer",
    "IngestResult",
    "ObsidianExporter",
    "ObsidianImporter",
    "SyncRegistry",
    "ingest_directory",
    "ingest_file",
]

#: Registry of available exporters keyed by integration name.
EXPORTERS: dict[str, type[Exporter]] = {
    "obsidian": ObsidianExporter,
}

#: Registry of available importers keyed by integration name.
IMPORTERS: dict[str, type[Importer]] = {
    "github": GitHubImporter,
    "obsidian": ObsidianImporter,
}
