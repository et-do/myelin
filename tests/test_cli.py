"""Tests for CLI commands."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from myelin.cli import main
from myelin.config import MyelinSettings
from myelin.engine import MemoryEngine
from myelin.lock import DataDirLock
from tests.store.damaged_directory import damage, memory


@pytest.fixture(autouse=True)
def _isolate(tmp_settings: MyelinSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the CLI at a temp directory for each test."""
    monkeypatch.setattr("myelin.cli.settings", tmp_settings)


class TestVersionFlag:
    def test_prints_installed_version(self, capsys: pytest.CaptureFixture[str]) -> None:
        import myelin

        with patch("sys.argv", ["myelin", "--version"]), pytest.raises(SystemExit):
            main()
        assert capsys.readouterr().out.strip() == f"myelin-mcp {myelin.__version__}"


class TestStartingTheProgram:
    def test_it_runs_as_a_module(self, tmp_path: Path) -> None:
        import myelin

        result = subprocess.run(
            [sys.executable, "-m", "myelin.cli", "--version"],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "MYELIN_DATA_DIR": str(tmp_path)},
        )
        assert result.stdout.strip() == f"myelin-mcp {myelin.__version__}"

    def test_importing_it_loads_neither_chromadb_nor_a_model(
        self, tmp_path: Path
    ) -> None:
        """`myelin --help` and `myelin status` do not wait for the ML stack."""
        code = (
            "import sys, myelin.cli; "
            "heavy = {'torch', 'sentence_transformers', 'chromadb'}; "
            "heavy &= set(sys.modules); "
            "sys.exit(f'loaded at import: {sorted(heavy)}' if heavy else 0)"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "MYELIN_DATA_DIR": str(tmp_path)},
        )
        assert result.returncode == 0, result.stderr[-500:]


class TestCmdStatus:
    def test_prints_json_status(self, capsys: pytest.CaptureFixture[str]) -> None:
        with patch("sys.argv", ["myelin", "status"]):
            main()
        out = capsys.readouterr().out
        assert "memory_count" in out
        assert "data_dir" in out
        assert "embedding_model" in out
        assert "decay_timer_running" in out

    def test_status_shows_zero_count(self, capsys: pytest.CaptureFixture[str]) -> None:
        with patch("sys.argv", ["myelin", "status"]):
            main()
        out = capsys.readouterr().out
        assert '"memory_count": 0' in out


class TestCmdImport:
    def test_import_keeps_agent_namespace(
        self, engine: MemoryEngine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        backup = tmp_path / "backup.json"
        backup.write_text(
            json.dumps(
                [
                    {
                        "content": "Bot-only note about the nightly reindex job",
                        "agent_id": "ci-bot",
                    }
                ]
            )
        )
        with patch("sys.argv", ["myelin", "import", str(backup)]):
            main()
        assert engine.recall("nightly reindex job") == []
        assert len(engine.recall("nightly reindex job", agent_id="ci-bot")) == 1


class TestCmdBackup:
    def test_backs_up_and_says_how_to_restore(
        self,
        engine: MemoryEngine,
        tmp_settings: MyelinSettings,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        engine.store("The release branch is cut on the first Monday of the month")
        engine.close()
        dest = tmp_path / "backup"

        with patch("sys.argv", ["myelin", "backup", str(dest)]):
            main()

        out = capsys.readouterr().out
        assert f"to {dest}" in out
        assert f"in place of {tmp_settings.data_dir}" in out
        assert (dest / "chroma" / "chroma.sqlite3").is_file()

    def test_a_destination_in_use_exits_one_and_is_left_alone(
        self, engine: MemoryEngine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        engine.store("The release branch is cut on the first Monday of the month")
        engine.close()
        dest = tmp_path / "backup"
        dest.mkdir()
        (dest / "last-week.txt").write_text("keep me")

        with (
            patch("sys.argv", ["myelin", "backup", str(dest)]),
            pytest.raises(SystemExit) as stop,
        ):
            main()

        assert stop.value.code == 1
        assert "No backup was made" in capsys.readouterr().err
        assert [p.name for p in dest.iterdir()] == ["last-week.txt"]


class TestCmdReindex:
    def test_says_what_was_rebuilt(
        self,
        engine: MemoryEngine,
        tmp_settings: MyelinSettings,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        engine.store("The release branch is cut on the first Monday of the month")
        engine.close()

        with patch("sys.argv", ["myelin", "reindex"]):
            main()

        out = capsys.readouterr().out
        assert f"Rebuilt the vector index of {tmp_settings.data_dir}" in out
        assert "1 memories and 1 summaries" in out
        assert f"embedded with {tmp_settings.embedding_model}" in out
        found = engine.recall("when is the release branch cut")
        assert found[0]["content"].startswith("The release branch is cut")


class TestADamagedIndex:
    def test_status_reports_it_and_reindex_repairs_it(
        self, tmp_settings: MyelinSettings, capsys: pytest.CaptureFixture[str]
    ) -> None:
        damage(tmp_settings.data_dir)

        with patch("sys.argv", ["myelin", "status"]):
            main()
        before = json.loads(capsys.readouterr().out)
        with patch("sys.argv", ["myelin", "reindex"]):
            main()
        capsys.readouterr()
        with patch("sys.argv", ["myelin", "status"]):
            main()
        after = json.loads(capsys.readouterr().out)

        assert before["vector_index"].startswith("damaged: 20 ")
        assert "run `myelin reindex`" in before["vector_index"]
        assert after["vector_index"] == "ok"
        assert after["memory_count"] == before["memory_count"] == 24

    def test_a_command_that_searches_exits_one_and_names_the_repair(
        self, tmp_settings: MyelinSettings, capsys: pytest.CaptureFixture[str]
    ) -> None:
        damage(tmp_settings.data_dir)

        with (
            patch("sys.argv", ["myelin", "debug-recall", memory(20)]),
            pytest.raises(SystemExit) as stop,
        ):
            main()

        assert stop.value.code == 1
        assert "run `myelin reindex`" in capsys.readouterr().err


class TestADirectoryAnotherProcessKeeps:
    def test_a_command_gives_up_with_the_reason_and_no_traceback(
        self,
        tmp_settings: MyelinSettings,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr("myelin.store.chroma._TURN_WAIT_SECONDS", 0.2)
        other = DataDirLock(tmp_settings.data_dir)
        other.acquire()
        try:
            with (
                patch("sys.argv", ["myelin", "stats"]),
                pytest.raises(SystemExit) as stop,
            ):
                main()
        finally:
            other.release()

        assert stop.value.code == 1
        err = capsys.readouterr().err
        assert "Another Myelin process" in err
        assert "Traceback" not in err


class TestCmdScan:
    TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"

    @pytest.fixture()
    def leaky(self, tmp_settings: MyelinSettings) -> None:
        old = MemoryEngine(tmp_settings.model_copy(update={"secret_scan": "off"}))
        old.store(f"The release bot pushes tags with {self.TOKEN} from the CI runner")
        old.close()

    def test_clean_store_exits_zero(self, capsys: pytest.CaptureFixture[str]) -> None:
        with patch("sys.argv", ["myelin", "scan"]):
            main()
        assert "No credentials found" in capsys.readouterr().out

    def test_findings_exit_one_and_never_print_the_credential(
        self, leaky: None, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with patch("sys.argv", ["myelin", "scan"]), pytest.raises(SystemExit) as stop:
            main()
        out = capsys.readouterr().out
        assert stop.value.code == 1
        assert "github-token" in out
        assert "myelin scan --redact" in out
        assert self.TOKEN not in out

    def test_redact_cleans_up_and_exits_zero(
        self, leaky: None, engine: MemoryEngine, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with patch("sys.argv", ["myelin", "scan", "--redact"]):
            main()
        out = capsys.readouterr().out
        assert "Blanked out in place" in out
        assert "Rotate" in out
        assert self.TOKEN not in json.dumps(engine.memories())

        with patch("sys.argv", ["myelin", "scan"]):
            main()  # nothing left: no SystemExit
        assert "No credentials found" in capsys.readouterr().out

    def test_json_output(self, leaky: None, capsys: pytest.CaptureFixture[str]) -> None:
        with patch("sys.argv", ["myelin", "scan", "--json"]), pytest.raises(SystemExit):
            main()
        report = json.loads(capsys.readouterr().out)
        assert report["scanned"] == 1
        assert report["found"][0]["kinds"] == ["github-token"]


class TestCmdDecay:
    def test_decay_no_stale(self, capsys: pytest.CaptureFixture[str]) -> None:
        with patch("sys.argv", ["myelin", "decay"]):
            main()
        out = capsys.readouterr().out
        assert "No stale memories" in out


class TestCmdServe:
    def test_serve_calls_server_main(self) -> None:
        with (
            patch("sys.argv", ["myelin", "serve"]),
            patch("myelin.mcp.main") as mock_serve,
        ):
            main()
        mock_serve.assert_called_once()


class TestCmdConsolidate:
    def test_consolidate_prints_json(self, capsys: pytest.CaptureFixture[str]) -> None:
        with patch("sys.argv", ["myelin", "consolidate"]):
            main()
        out = capsys.readouterr().out
        assert "memories_replayed" in out
        assert "entities_found" in out


class TestMainNoArgs:
    def test_no_args_prints_help(self, capsys: pytest.CaptureFixture[str]) -> None:
        with patch("sys.argv", ["myelin"]), pytest.raises(SystemExit, match="0"):
            main()
        out = capsys.readouterr().out
        assert "usage" in out.lower() or "myelin" in out.lower()


class TestCmdExportMd:
    """Tests for the export-md subcommand."""

    def test_empty_store_creates_no_files(
        self, tmp_path: pytest.TempPathFactory, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out_dir = tmp_path / "exports"
        with patch("sys.argv", ["myelin", "export-md", str(out_dir)]):
            main()
        assert out_dir.exists()
        assert list(out_dir.iterdir()) == []
        assert "Exported 0 memories" in capsys.readouterr().out

    def test_exported_file_has_frontmatter_and_content(
        self,
        engine: MemoryEngine,
        tmp_path: pytest.TempPathFactory,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        engine.store(
            "This is a test memory",
            project="myproj",
            scope="tests",
            memory_type="semantic",
        )
        out_dir = tmp_path / "exports"
        with patch("sys.argv", ["myelin", "export-md", str(out_dir)]):
            main()
        files = list(out_dir.glob("*.md"))
        assert len(files) == 1
        text = files[0].read_text(encoding="utf-8")
        assert text.startswith("---\n")
        assert "project: myproj" in text
        assert "scope: tests" in text
        assert "memory_type: semantic" in text
        assert "This is a test memory" in text
        assert "Exported 1 memories" in capsys.readouterr().out

    def test_file_named_by_memory_id(
        self, engine: MemoryEngine, tmp_path: pytest.TempPathFactory
    ) -> None:
        result = engine.store("Another memory for naming test")
        mid = result["id"]
        out_dir = tmp_path / "named"
        with patch("sys.argv", ["myelin", "export-md", str(out_dir)]):
            main()
        assert (out_dir / f"{mid}.md").exists()

    def test_empty_metadata_fields_omitted(
        self, engine: MemoryEngine, tmp_path: pytest.TempPathFactory
    ) -> None:
        engine.store("Minimal memory to test that empty frontmatter fields are omitted")
        out_dir = tmp_path / "min"
        with patch("sys.argv", ["myelin", "export-md", str(out_dir)]):
            main()
        text = next(iter(out_dir.glob("*.md"))).read_text(encoding="utf-8")
        # Fields with empty values should not appear in frontmatter
        assert "project: \n" not in text
        assert "scope: \n" not in text


class TestCmdImportMd:
    """Tests for the import-md subcommand."""

    def test_import_roundtrip(
        self,
        engine: MemoryEngine,
        tmp_path: pytest.TempPathFactory,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """export-md produces files that import-md can ingest without error."""
        engine.store(
            "Roundtrip test memory for markdown export and import validation",
            project="demo",
            scope="roundtrip",
        )
        out_dir = tmp_path / "round"
        with patch("sys.argv", ["myelin", "export-md", str(out_dir)]):
            main()
        capsys.readouterr()  # discard export output

        # Files should exist and be importable (import-md counts stored or skipped)
        assert len(list(out_dir.glob("*.md"))) == 1
        with patch("sys.argv", ["myelin", "import-md", str(out_dir)]):
            main()
        out = capsys.readouterr().out
        # The memory is a duplicate — it will be updated or skipped either way
        assert "memories" in out

    def test_import_parses_frontmatter_metadata(
        self,
        tmp_path: pytest.TempPathFactory,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        md_dir = tmp_path / "md_in"
        md_dir.mkdir()
        (md_dir / "mem1.md").write_text(
            "---\nproject: proj1\nscope: sc1\nmemory_type: episodic\n---\n\n"
            "Content body long enough to pass minimum length validation",
            encoding="utf-8",
        )
        with patch("sys.argv", ["myelin", "import-md", str(md_dir)]):
            main()
        out = capsys.readouterr().out
        assert "Imported 1 memories" in out

    def test_import_skips_empty_body(
        self,
        tmp_path: pytest.TempPathFactory,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        md_dir = tmp_path / "empty_body"
        md_dir.mkdir()
        (md_dir / "empty.md").write_text(
            "---\nproject: p\n---\n\n",
            encoding="utf-8",
        )
        with patch("sys.argv", ["myelin", "import-md", str(md_dir)]):
            main()
        out = capsys.readouterr().out
        assert "0 memories" in out

    def test_import_no_md_files(
        self,
        tmp_path: pytest.TempPathFactory,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        md_dir = tmp_path / "empty_dir"
        md_dir.mkdir()
        with patch("sys.argv", ["myelin", "import-md", str(md_dir)]):
            main()
        out = capsys.readouterr().out
        assert "No .md files found" in out

    def test_import_without_frontmatter(
        self,
        tmp_path: pytest.TempPathFactory,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Files with no frontmatter should still be imported as raw content."""
        md_dir = tmp_path / "raw"
        md_dir.mkdir()
        (md_dir / "raw.md").write_text(
            "Just plain content with no frontmatter block",
            encoding="utf-8",
        )
        with patch("sys.argv", ["myelin", "import-md", str(md_dir)]):
            main()
        out = capsys.readouterr().out
        assert "Imported 1 memories" in out

    def test_import_custom_source_label(
        self,
        tmp_path: pytest.TempPathFactory,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        md_dir = tmp_path / "custom_src"
        md_dir.mkdir()
        (md_dir / "m.md").write_text(
            "Content for source label test",
            encoding="utf-8",
        )
        with patch(
            "sys.argv", ["myelin", "import-md", str(md_dir), "--source", "test-run"]
        ):
            main()
        out = capsys.readouterr().out
        assert "Imported 1 memories" in out
