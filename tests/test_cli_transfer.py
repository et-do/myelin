"""The commands that move memories in and out as files, run through main().

JSON export and import, incremental Markdown export and import, ingest, the
Obsidian vault and git history.  The adapters have tests of their own under
``tests/integrations/``; these check what the commands do with them: the
arguments, what is printed, and where the record of an incremental run goes.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from myelin.cli import main
from myelin.config import MyelinSettings
from myelin.engine import MemoryEngine

DEPLOY = "Deploys go out on Tuesdays after the staging smoke test has passed"
BACKUPS = "The Postgres backups are kept for thirty days in the eu-west bucket"
ONCALL = "The on-call engineer rotates every Monday at ten in the morning"


@pytest.fixture(autouse=True)
def _isolate(tmp_settings: MyelinSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the CLI at a temp directory for each test."""
    monkeypatch.setattr("myelin.cli.settings", tmp_settings)


@pytest.fixture()
def elsewhere(tmp_path: Path) -> MyelinSettings:
    """A second, empty data directory; ask for it to point the CLI there."""
    return MyelinSettings(data_dir=tmp_path / "elsewhere")


def run(*argv: str) -> None:
    with patch("sys.argv", ["myelin", *argv]):
        main()


def stored_in(cfg: MyelinSettings) -> list[dict[str, object]]:
    engine = MemoryEngine(cfg)
    try:
        return engine.memories()
    finally:
        engine.close()


class TestExportAndImport:
    def test_export_writes_every_memory_to_a_file(
        self, engine: MemoryEngine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        engine.store(DEPLOY, project="ops")
        engine.store(BACKUPS, project="ops")
        target = tmp_path / "memories.json"

        run("export", str(target))

        exported = json.loads(target.read_text())
        assert sorted(m["content"] for m in exported) == sorted([DEPLOY, BACKUPS])
        assert {m["project"] for m in exported} == {"ops"}
        assert capsys.readouterr().out == f"Exported 2 memories to {target}\n"

    def test_export_prints_to_the_terminal_without_a_file(
        self, engine: MemoryEngine, capsys: pytest.CaptureFixture[str]
    ) -> None:
        engine.store(DEPLOY)

        run("export")

        assert [m["content"] for m in json.loads(capsys.readouterr().out)] == [DEPLOY]

    def test_an_export_is_imported_into_another_directory(
        self,
        engine: MemoryEngine,
        elsewhere: MyelinSettings,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        engine.store(DEPLOY, project="ops", scope="release")
        engine.store(BACKUPS)
        target = tmp_path / "memories.json"
        run("export", str(target))
        capsys.readouterr()

        monkeypatch.setattr("myelin.cli.settings", elsewhere)
        run("import", str(target))

        assert capsys.readouterr().out == "Imported 2 memories (0 skipped).\n"
        arrived = {m["content"]: m for m in stored_in(elsewhere)}
        assert set(arrived) == {DEPLOY, BACKUPS}
        assert arrived[DEPLOY]["project"] == "ops"
        assert arrived[DEPLOY]["scope"] == "release"

    def test_import_skips_entries_without_content(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        source = tmp_path / "memories.json"
        source.write_text(json.dumps([{"content": DEPLOY}, {"project": "ops"}]))

        run("import", str(source))

        assert capsys.readouterr().out == "Imported 1 memories (1 skipped).\n"


class TestAPathThatCannotBeUsed:
    """The command says in a line what is wrong with the path, and does not start."""

    @pytest.mark.parametrize(
        ("command", "path", "problem"),
        [
            ("import", "missing.json", "does not exist"),
            ("import", "a-folder", "is not a file"),
            ("import-md", "missing", "does not exist"),
            ("import-md", "a-file.txt", "is not a folder"),
            ("ingest", "missing", "does not exist"),
            ("obsidian-import", "missing", "does not exist"),
            ("obsidian-import", "a-folder", "has no Memories folder"),
            ("export", "missing/memories.json", "does not exist"),
            ("export", "a-folder", "is a folder"),
            ("export-md", "a-file.txt", "is not a folder"),
            ("obsidian-export", "a-file.txt", "is not a folder"),
        ],
    )
    def test_the_command_names_the_path_and_the_problem(
        self,
        command: str,
        path: str,
        problem: str,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        (tmp_path / "a-folder").mkdir()
        (tmp_path / "a-file.txt").write_text("text")
        target = str(tmp_path / path)

        with pytest.raises(SystemExit) as stopped:
            run(command, target)

        assert stopped.value.code == 2
        message = capsys.readouterr().err
        assert problem in message
        assert f"myelin {command}: error:" in message

    @pytest.mark.parametrize(
        "written", ["not json", "{}", '["a line of text"]', "\x00\xff\xfe"]
    )
    def test_import_refuses_a_file_that_is_no_export(
        self,
        written: str,
        tmp_path: Path,
        tmp_settings: MyelinSettings,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        source = tmp_path / "notes.json"
        source.write_bytes(written.encode("latin-1"))

        with pytest.raises(SystemExit) as stopped:
            run("import", str(source))

        assert stopped.value.code == 1
        assert f"{source} is not a list of memories" in capsys.readouterr().err
        assert stored_in(tmp_settings) == []


class TestIncrementalMarkdown:
    def test_a_second_export_writes_only_what_is_new(
        self,
        engine: MemoryEngine,
        tmp_settings: MyelinSettings,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        engine.store(DEPLOY)
        engine.store(BACKUPS)
        folder = tmp_path / "md"

        run("export-md", str(folder), "--incremental")
        first = capsys.readouterr().out
        run("export-md", str(folder), "--incremental")
        second = capsys.readouterr().out
        engine.store(ONCALL)
        run("export-md", str(folder), "--incremental")
        third = capsys.readouterr().out

        assert first == f"Exported 2 memories to {folder}/ (2 written, 0 unchanged)\n"
        assert second == f"Exported 2 memories to {folder}/ (0 written, 2 unchanged)\n"
        assert third == f"Exported 3 memories to {folder}/ (1 written, 2 unchanged)\n"
        assert len(list(folder.glob("*.md"))) == 3
        # What was exported is remembered in the data directory it came from.
        assert (tmp_settings.data_dir / "sync.db").is_file()

    def test_a_second_import_skips_the_files_it_has_seen(
        self,
        tmp_settings: MyelinSettings,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        folder = tmp_path / "md"
        folder.mkdir()
        (folder / "deploy.md").write_text(f"---\nproject: ops\n---\n\n{DEPLOY}")
        (folder / "backups.md").write_text(BACKUPS)

        run("import-md", str(folder), "--incremental")
        first = capsys.readouterr().out
        run("import-md", str(folder), "--incremental")
        second = capsys.readouterr().out
        (folder / "oncall.md").write_text(ONCALL)
        run("import-md", str(folder), "--incremental")
        third = capsys.readouterr().out

        assert first == (
            f"Imported 2 memories (0 skipped) from {folder}/ (0 files unchanged)\n"
        )
        assert second == (
            f"Imported 0 memories (0 skipped) from {folder}/ (2 files unchanged)\n"
        )
        assert third == (
            f"Imported 1 memories (0 skipped) from {folder}/ (2 files unchanged)\n"
        )
        assert (tmp_settings.data_dir / "sync.db").is_file()
        projects = {m["content"]: m.get("project") for m in stored_in(tmp_settings)}
        assert projects == {DEPLOY: "ops", BACKUPS: None, ONCALL: None}


class TestTheHeaderOfAMarkdownFile:
    """import-md reads what a file says about its memory between the two
    ``---`` lines, also when the file was written by hand or by Obsidian."""

    def _imported(self, tmp_path: Path, cfg: MyelinSettings, text: str) -> dict:  # type: ignore[type-arg]
        folder = tmp_path / "md"
        folder.mkdir()
        (folder / "note.md").write_text(text)
        run("import-md", str(folder))
        (memory,) = stored_in(cfg)
        return memory

    def test_a_key_left_empty_does_not_take_the_next_line(
        self, tmp_settings: MyelinSettings, tmp_path: Path
    ) -> None:
        """ "project:" with nothing after it used to become "scope: release"."""
        memory = self._imported(
            tmp_path, tmp_settings, f"---\nproject:\nscope: release\n---\n\n{DEPLOY}"
        )
        assert not memory.get("project")
        assert memory["scope"] == "release"

    def test_a_list_of_tags_is_read_whole(
        self, tmp_settings: MyelinSettings, tmp_path: Path
    ) -> None:
        memory = self._imported(
            tmp_path,
            tmp_settings,
            f"---\ntags:\n  - deploy\n  - release-day\n---\n\n{DEPLOY}",
        )
        assert memory["tags"] == "deploy,release-day"

    def test_quotes_around_a_value_are_not_part_of_it(
        self, tmp_settings: MyelinSettings, tmp_path: Path
    ) -> None:
        memory = self._imported(
            tmp_path, tmp_settings, f'---\nproject: "ops team"\n---\n\n{DEPLOY}'
        )
        assert memory["project"] == "ops team"


class TestIngest:
    @pytest.fixture()
    def notes(self, tmp_path: Path) -> Path:
        folder = tmp_path / "notes"
        (folder / "team").mkdir(parents=True)
        (folder / "deploy.md").write_text(DEPLOY)
        (folder / "team" / "oncall.txt").write_text(ONCALL)
        return folder

    def test_loads_a_folder_and_the_folders_in_it(
        self,
        notes: Path,
        tmp_settings: MyelinSettings,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        run("ingest", str(notes), "--project", "ops", "--scope", "runbook")

        assert capsys.readouterr().out == "Ingested: 2 stored, 0 skipped\n"
        loaded = stored_in(tmp_settings)
        assert {m["content"] for m in loaded} == {DEPLOY, ONCALL}
        assert {(m["project"], m["scope"], m["source"]) for m in loaded} == {
            ("ops", "runbook", "ingest")
        }

    def test_no_recursive_stays_in_the_folder_itself(
        self,
        notes: Path,
        tmp_settings: MyelinSettings,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        run("ingest", str(notes), "--no-recursive", "--source", "wiki")

        assert capsys.readouterr().out == "Ingested: 1 stored, 0 skipped\n"
        assert [(m["content"], m["source"]) for m in stored_in(tmp_settings)] == [
            (DEPLOY, "wiki")
        ]


class TestObsidian:
    @pytest.fixture()
    def vault(
        self, engine: MemoryEngine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> Path:
        """A vault exported from two memories of different projects."""
        engine.store(
            DEPLOY,
            project="ops",
            scope="release",
            memory_type="procedural",
            tags="deploy,release-day",
        )
        engine.store(BACKUPS, project="data", memory_type="semantic")
        return tmp_path / "vault"

    def test_export_writes_one_note_per_memory(
        self, vault: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        run("obsidian-export", str(vault))

        assert capsys.readouterr().out == f"Exported 2 memories to {vault}/\n"
        notes = [p.read_text() for p in (vault / "Memories").rglob("*.md")]
        assert len(notes) == 2
        assert any(DEPLOY in note for note in notes)

    @pytest.mark.parametrize(
        "choice",
        [["--project", "ops"], ["--type", "procedural"], ["--scope", "release"]],
    )
    def test_export_takes_only_what_was_asked_for(
        self, vault: Path, choice: list[str], capsys: pytest.CaptureFixture[str]
    ) -> None:
        run("obsidian-export", str(vault), *choice)

        assert capsys.readouterr().out == f"Exported 1 memories to {vault}/\n"
        (note,) = (vault / "Memories").rglob("*.md")
        assert DEPLOY in note.read_text()

    def test_a_second_export_writes_only_what_is_new(
        self,
        vault: Path,
        tmp_settings: MyelinSettings,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        run("obsidian-export", str(vault), "--incremental")
        first = capsys.readouterr().out
        run("obsidian-export", str(vault), "--incremental")
        second = capsys.readouterr().out

        assert first == f"Exported 2 memories to {vault}/ (2 written, 0 unchanged)\n"
        assert second == f"Exported 2 memories to {vault}/ (0 written, 2 unchanged)\n"
        assert (tmp_settings.data_dir / "sync.db").is_file()

    def test_a_vault_is_imported_into_another_directory(
        self,
        vault: Path,
        elsewhere: MyelinSettings,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        run("obsidian-export", str(vault))
        capsys.readouterr()

        monkeypatch.setattr("myelin.cli.settings", elsewhere)
        run("obsidian-import", str(vault))

        assert capsys.readouterr().out == (
            f"Imported 2 memories (0 skipped) from {vault}/\n"
        )
        arrived = {m["content"]: m for m in stored_in(elsewhere)}
        assert set(arrived) == {DEPLOY, BACKUPS}
        assert arrived[DEPLOY]["project"] == "ops"
        assert arrived[DEPLOY]["scope"] == "release"
        assert arrived[DEPLOY]["memory_type"] == "procedural"
        assert arrived[DEPLOY].get("tags") == "deploy,release-day"
        assert not arrived[BACKUPS].get("tags")

    def test_a_vault_imported_into_the_store_it_came_from_adds_nothing(
        self,
        vault: Path,
        tmp_settings: MyelinSettings,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        run("obsidian-export", str(vault))
        capsys.readouterr()

        run("obsidian-import", str(vault))

        assert capsys.readouterr().out == (
            f"Imported 0 memories (2 skipped) from {vault}/\n"
        )
        assert sorted(str(m["content"]) for m in stored_in(tmp_settings)) == sorted(
            [DEPLOY, BACKUPS]
        )

    def test_a_second_import_skips_the_notes_it_has_seen(
        self,
        vault: Path,
        elsewhere: MyelinSettings,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        run("obsidian-export", str(vault))
        capsys.readouterr()

        monkeypatch.setattr("myelin.cli.settings", elsewhere)
        run("obsidian-import", str(vault), "--incremental", "--source", "vault")
        first = capsys.readouterr().out
        run("obsidian-import", str(vault), "--incremental", "--source", "vault")
        second = capsys.readouterr().out

        assert first == (
            f"Imported 2 memories (0 skipped) from {vault}/ (0 files unchanged)\n"
        )
        assert second == (
            f"Imported 0 memories (0 skipped) from {vault}/ (2 files unchanged)\n"
        )
        assert (elsewhere.data_dir / "sync.db").is_file()


class TestAgentNamespace:
    """A memory that belongs to one agent still does after a trip through files."""

    # The command that writes, the one that reads, and what is written.
    TRIPS = (
        ("export", "import", "memories.json"),
        ("export", "ingest", "memories.json"),
        ("export-md", "import-md", "markdown"),
        ("export-md", "ingest", "markdown"),
        ("obsidian-export", "obsidian-import", "vault"),
    )

    @pytest.fixture(autouse=True)
    def _one_shared_and_one_private_memory(self, engine: MemoryEngine) -> None:
        engine.store(DEPLOY, project="ops")
        engine.store(ONCALL, project="ops", agent_id="ci-bot")

    @pytest.mark.parametrize(("out", "back", "name"), TRIPS)
    def test_it_arrives_in_the_namespace_it_left(
        self,
        out: str,
        back: str,
        name: str,
        elsewhere: MyelinSettings,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        run(out, str(tmp_path / name))

        monkeypatch.setattr("myelin.cli.settings", elsewhere)
        run(back, str(tmp_path / name))

        owners = {m["content"]: m.get("agent_id") or "" for m in stored_in(elsewhere)}
        assert owners == {DEPLOY: "", ONCALL: "ci-bot"}

    @pytest.mark.parametrize(("out", "back", "name"), TRIPS)
    def test_read_into_the_store_it_came_from_it_is_not_stored_again(
        self,
        out: str,
        back: str,
        name: str,
        tmp_settings: MyelinSettings,
        tmp_path: Path,
    ) -> None:
        """It used to come back as a shared memory, which the duplicate
        check does not compare with the agent's own."""
        run(out, str(tmp_path / name))
        run(back, str(tmp_path / name))

        owners = [
            (m["content"], m.get("agent_id") or "") for m in stored_in(tmp_settings)
        ]
        assert sorted(owners) == sorted([(DEPLOY, ""), (ONCALL, "ci-bot")])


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
