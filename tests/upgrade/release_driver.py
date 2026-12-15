"""Run by a *released* Myelin, not by the checkout.

Stores in a fresh data directory what a user of that release would have
there, the way the MCP server does it, and prints one line of JSON saying
which release ran.  The upgrade tests then open the directory with the
checkout.

    python release_driver.py <data directory>

Nothing from the tests may be used here: the release's ``myelin`` is the only
one on the path.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import myelin
from myelin.config import MyelinSettings
from myelin.engine import MemoryEngine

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


def main() -> None:
    engine = MemoryEngine(MyelinSettings(data_dir=Path(sys.argv[1])))
    try:
        ids = [engine.store(**note).get("id") for note in NOTES]
        engine.pin(str(ids[0]), label="release day")
        # A recall leaves access counts and co-access weights behind.
        engine.recall("when do deploys go out", project="ops")
    finally:
        engine.close()
    print(json.dumps({"release": myelin.__version__, "code": myelin.__file__}))


if __name__ == "__main__":
    main()
