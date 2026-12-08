"""``myelin github-import``, run through main()."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from myelin.cli import main
from myelin.config import MyelinSettings
from myelin.engine import MemoryEngine


@pytest.fixture(autouse=True)
def _isolate(tmp_settings: MyelinSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the CLI at a temp directory for each test."""
    monkeypatch.setattr("myelin.cli.settings", tmp_settings)


def run(*argv: str) -> None:
    with patch("sys.argv", ["myelin", *argv]):
        main()


def stored_in(cfg: MyelinSettings) -> list[dict[str, object]]:
    engine = MemoryEngine(cfg)
    try:
        return engine.memories()
    finally:
        engine.close()


def git(repo: Path, *command: str) -> None:
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    subprocess.run(
        ["git", "-C", str(repo), *identity, *command], check=True, capture_output=True
    )


def commit(repo: Path, filename: str, message: str) -> None:
    (repo / filename).write_text(message)
    git(repo, "add", ".")
    git(repo, "commit", "-m", message)


class TestGithubImport:
    @pytest.fixture()
    def repo(self, tmp_path: Path) -> Path:
        repo = tmp_path / "service"
        repo.mkdir()
        git(repo, "init")
        commit(repo, "limiter.py", "Add a rate limiter to the sign-in endpoint")
        commit(repo, "cache.py", "Cache the product catalogue for five minutes")
        return repo

    def test_every_commit_becomes_a_memory(
        self,
        repo: Path,
        tmp_settings: MyelinSettings,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        run("github-import", str(repo), "--project", "shop", "--scope", "history")

        assert capsys.readouterr().out == (
            f"Imported 2 memories (0 skipped) from {repo}\n"
        )
        imported = stored_in(tmp_settings)
        assert len(imported) == 2
        assert {(m["project"], m["scope"]) for m in imported} == {("shop", "history")}
        assert any("rate limiter" in str(m["content"]) for m in imported)

    def test_a_second_incremental_import_reads_only_the_new_commits(
        self,
        repo: Path,
        tmp_settings: MyelinSettings,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        run("github-import", str(repo), "--incremental")
        first = capsys.readouterr().out
        run("github-import", str(repo), "--incremental")
        second = capsys.readouterr().out
        commit(repo, "search.py", "Search the catalogue by product name and colour")
        run("github-import", str(repo), "--incremental")
        third = capsys.readouterr().out

        assert first == (
            f"Imported 2 memories (0 skipped) from {repo}"
            " (0 commits already up to date)\n"
        )
        assert second == (
            f"Imported 0 memories (0 skipped) from {repo}"
            " (2 commits already up to date)\n"
        )
        assert third == (
            f"Imported 1 memories (0 skipped) from {repo}"
            " (2 commits already up to date)\n"
        )
        # What was imported is remembered in the data directory it went to.
        assert (tmp_settings.data_dir / "sync.db").is_file()

    def test_a_commit_the_store_already_has_is_read_once_more_and_then_left(
        self, repo: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Imported without --incremental, or by a release that kept no
        usable record: the store turns the commits down as duplicates, and
        that is remembered too."""
        run("github-import", str(repo))
        capsys.readouterr()

        run("github-import", str(repo), "--incremental")
        first = capsys.readouterr().out
        run("github-import", str(repo), "--incremental")
        second = capsys.readouterr().out

        assert first == (
            f"Imported 0 memories (2 skipped) from {repo}"
            " (0 commits already up to date)\n"
        )
        assert second == (
            f"Imported 0 memories (0 skipped) from {repo}"
            " (2 commits already up to date)\n"
        )

    def test_a_folder_that_is_no_repository_exits_one(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as stopped:
            run("github-import", str(tmp_path))

        assert stopped.value.code == 1
        assert capsys.readouterr().out.startswith("Error: ")
