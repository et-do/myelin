"""Run by a *released* Myelin, not by the checkout.

Stores in a fresh data directory what a user of that release would have
there, and prints one line of JSON saying which release ran and how.  The
upgrade tests then open the directory with the checkout.

    python release_driver.py <data directory>

Only what every release since 0.4 offers may be used here, and nothing from
the tests: the release's ``myelin`` is the only one on the path.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import myelin
from myelin.config import MyelinSettings

RUNBOOK = " ".join(
    f"Step {n} of the failover runbook moves replica {n} to the standby region."
    for n in range(24)
)

# What goes in: short notes, one that belongs to a single agent, one with a
# password in it, and a document long enough for several chunks.
NOTES: list[dict[str, str]] = [
    {
        "content": "Deploys go out on Tuesdays after the staging smoke test passed",
        "project": "ops",
        "scope": "deploy",
        "tags": "release,schedule",
    },
    {
        "content": "The Postgres backups are kept for thirty days in eu-west",
        "project": "ops",
        "scope": "database",
    },
    {
        "content": "The on-call engineer rotates every Monday at ten in the morning",
        "project": "ops",
    },
    {
        "content": "Copilot was told to keep pull requests small, one change in each",
        "project": "ops",
        "agent_id": "copilot",
    },
    {
        "content": "The reporting job reads from "
        "postgres://reports:tr0ub4dor-horse@db.internal/warehouse every night",
        "project": "ops",
        "scope": "database",
    },
    {"content": RUNBOOK, "project": "ops", "scope": "failover"},
]


def _through_the_engine(cfg: MyelinSettings) -> bool:
    """Store as the MCP server does; False if this release has no engine yet."""
    try:
        from myelin.engine import MemoryEngine
    except ImportError:
        return False
    engine = MemoryEngine(cfg)
    try:
        ids = [engine.store(**note).get("id") for note in NOTES]
        engine.pin(str(ids[0]), label="release day")
        # A recall leaves access counts and co-access weights behind.
        engine.recall("when do deploys go out", project="ops")
    finally:
        engine.close()
    return True


def _through_the_store(cfg: MyelinSettings) -> None:
    """Store with the store class, which every release has."""
    from myelin.models import MemoryMetadata
    from myelin.store.hippocampus import Hippocampus

    store = Hippocampus(cfg=cfg)
    for note in NOTES:
        fields: dict[str, Any] = {k: v for k, v in note.items() if k != "content"}
        if "tags" in fields:
            fields["tags"] = fields["tags"].split(",")
        store.store(note["content"], MemoryMetadata(**fields))


def main() -> None:
    cfg = MyelinSettings(data_dir=Path(sys.argv[1]))
    engine = _through_the_engine(cfg)
    if not engine:
        _through_the_store(cfg)
    print(
        json.dumps(
            {
                "release": myelin.__version__,
                "code": myelin.__file__,
                "through": "engine" if engine else "store",
            }
        )
    )


if __name__ == "__main__":
    main()
