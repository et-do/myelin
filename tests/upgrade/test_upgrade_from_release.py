"""A data directory written by a release is still good after the upgrade.

The newest release is fetched from PyPI (its code only; the dependencies are
the checkout's), stores a user's memories in a fresh directory, and the
checkout then opens that directory: the migrations run, everything is
found again, nothing leaks, and the directory can be backed up and added to.

The migration tests write the old records themselves; these let the old code
write them.  They need PyPI and half a minute, so they are not part of the
plain suite.  CI runs them in a job of their own; locally::

    uv run pytest tests/upgrade -m upgrade -n 0
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest

from myelin.config import MyelinSettings
from myelin.engine import MemoryEngine
from myelin.store.migrations import SCHEMA_VERSION
from tests.upgrade.release_driver import NOTES

pytestmark = pytest.mark.upgrade

DRIVER = Path(__file__).with_name("release_driver.py")
PASSWORD = "tr0ub4dor-horse"

# The newest release on PyPI, whichever it is.  When the checkout changes what
# is stored, this is the release whose directories have to survive it.
RELEASE = "myelin-mcp"


def _install(release: str, target: Path) -> None:
    """Put the release's own code, without its dependencies, into *target*."""
    uv = shutil.which("uv")
    installer = [uv, "pip"] if uv else [sys.executable, "-m", "pip"]
    done = subprocess.run(
        [*installer, "install", "--quiet", "--no-deps", "--target", target, release],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, f"could not get {release} from PyPI: {done.stderr}"


def _write_with(release: str, home: Path) -> Path:
    """Let *release* store the notes in a new data directory under *home*."""
    code = home / "release"
    _install(release, code)
    ran = subprocess.run(
        [sys.executable, str(DRIVER), str(home / "data")],
        # The release's myelin comes before the checkout's on the path.
        env={**os.environ, "PYTHONPATH": str(code)},
        cwd=home,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert ran.returncode == 0, ran.stderr[-2000:]
    report: dict[str, Any] = json.loads(ran.stdout.strip().splitlines()[-1])
    assert Path(report["code"]).is_relative_to(code), "the checkout ran, not a release"
    return home / "data"


@pytest.fixture(scope="session")
def written_by_the_release(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A data directory the release has stored the notes in.

    Written once per run; the tests work on copies.
    """
    data_dir: Path = _write_with(RELEASE, tmp_path_factory.mktemp("release"))
    return data_dir


@pytest.fixture()
def upgraded(written_by_the_release: Path, tmp_path: Path) -> Generator[MemoryEngine]:
    """The checkout's engine on a copy of the directory the release wrote."""
    data_dir = tmp_path / "data"
    shutil.copytree(written_by_the_release, data_dir)
    engine = MemoryEngine(MyelinSettings(data_dir=data_dir))
    yield engine
    engine.close()


def _texts(results: list[dict[str, Any]]) -> list[str]:
    return [str(result["content"]) for result in results]


def test_the_directory_is_migrated_and_whole(upgraded: MemoryEngine) -> None:
    status = upgraded.status()

    assert status["schema_version"] == SCHEMA_VERSION
    assert status["vector_index"] == "ok"
    stored = [memory["content"] for memory in upgraded.memories()]
    assert status["memory_count"] == len(stored) > len(NOTES)  # one is in chunks
    for note in NOTES[:4]:
        assert note["content"] in stored
    assert any("Step 23 of the failover runbook" in text for text in stored)


@pytest.mark.parametrize(
    ("question", "found"),
    [
        ("when do deploys go out", "Deploys go out on Tuesdays"),
        ("how long are the database backups kept", "kept for thirty days"),
        ("who is on call and when does it change", "rotates every Monday"),
        ("which step moves replica 17", "moves replica 17 to the standby"),
    ],
)
def test_what_the_release_stored_is_found(
    upgraded: MemoryEngine, question: str, found: str
) -> None:
    results = upgraded.recall(question, project="ops")

    assert any(found in text for text in _texts(results))


def test_a_memory_of_one_agent_stays_with_that_agent(upgraded: MemoryEngine) -> None:
    question = "how large should pull requests be"

    shared_only = _texts(upgraded.recall(question))
    with_its_own = _texts(upgraded.recall(question, agent_id="copilot"))

    assert not any("pull requests small" in text for text in shared_only)
    assert any("pull requests small" in text for text in with_its_own)


def test_a_password_a_release_stored_does_not_come_back(
    upgraded: MemoryEngine,
) -> None:
    results = upgraded.recall("where does the reporting job read from", n_results=10)

    texts = _texts(results)
    assert any("The reporting job reads from" in text for text in texts)
    assert not any(PASSWORD in text for text in texts)


def test_a_pin_survives(upgraded: MemoryEngine) -> None:
    results = upgraded.recall("how long are the database backups kept")

    assert upgraded.status()["pinned_count"] == 1
    assert [r["content"] for r in results if r["pinned"]] == [NOTES[0]["content"]]


def test_the_directory_can_be_added_to_and_backed_up(
    upgraded: MemoryEngine, tmp_path: Path
) -> None:
    before = upgraded.status()["memory_count"]
    coffee = "The office coffee machine is descaled on the first Friday of the month"

    assert upgraded.store(coffee, project="office")["status"] == "stored"

    assert upgraded.status()["memory_count"] == before + 1
    assert coffee in _texts(upgraded.recall("when is the coffee machine descaled"))
    assert "Deploys go out" in "".join(
        _texts(upgraded.recall("when do deploys go out"))
    )

    upgraded.backup(tmp_path / "backup")
    copy = MemoryEngine(MyelinSettings(data_dir=tmp_path / "backup"))
    try:
        assert copy.status()["memory_count"] == before + 1
        assert copy.status()["vector_index"] == "ok"
        assert coffee in _texts(copy.recall("when is the coffee machine descaled"))
    finally:
        copy.close()
