"""Tests for the Obsidian integration — exporter and importer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from myelin.integrations.obsidian import ObsidianExporter, ObsidianImporter

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SEMANTIC_MEMORY: dict[str, Any] = {
    "id": "abc12345def67890",
    "content": (
        "We use JWT RS256 for API auth because asymmetric keys let the gateway"
        " verify without the signing secret."
    ),
    "memory_type": "semantic",
    "project": "api",
    "scope": "auth",
    "source": "copilot",
    "created_at": "2025-01-01T00:00:00+00:00",
    "tags": "",
}

_EPISODIC_MEMORY: dict[str, Any] = {
    "id": "bbbbbbbbcccccccc",
    "content": (
        "Fixed a 500 error in the login endpoint caused by missing null-check"
        " on user.email."
    ),
    "memory_type": "episodic",
    "project": "api",
    "scope": "auth",
    "source": "copilot",
    "created_at": "2025-02-01T00:00:00+00:00",
    "tags": "bug,login",
}

_MEMORIES = [_SEMANTIC_MEMORY, _EPISODIC_MEMORY]


# ---------------------------------------------------------------------------
# ObsidianExporter
# ---------------------------------------------------------------------------


class TestObsidianExporter:
    def test_returns_count(self, tmp_path: Path) -> None:
        exporter = ObsidianExporter()
        count = exporter.export(_MEMORIES, tmp_path)
        assert count == 2

    def test_creates_memories_subfolders(self, tmp_path: Path) -> None:
        exporter = ObsidianExporter()
        exporter.export(_MEMORIES, tmp_path)
        assert (tmp_path / "Memories" / "semantic").is_dir()
        assert (tmp_path / "Memories" / "episodic").is_dir()

    def test_creates_index_note(self, tmp_path: Path) -> None:
        exporter = ObsidianExporter()
        exporter.export(_MEMORIES, tmp_path)
        index = tmp_path / "Memory Index.md"
        assert index.exists()
        text = index.read_text()
        assert "Myelin Memory Index" in text
        assert "2** memories" in text

    def test_note_contains_frontmatter(self, tmp_path: Path) -> None:
        exporter = ObsidianExporter()
        exporter.export([_SEMANTIC_MEMORY], tmp_path)
        notes = list((tmp_path / "Memories" / "semantic").glob("*.md"))
        assert len(notes) == 1
        text = notes[0].read_text()
        assert "---" in text
        assert "id: abc12345def67890" in text
        assert "memory_type: semantic" in text
        assert "project: api" in text
        assert "scope: auth" in text

    def test_note_contains_content(self, tmp_path: Path) -> None:
        exporter = ObsidianExporter()
        exporter.export([_SEMANTIC_MEMORY], tmp_path)
        notes = list((tmp_path / "Memories" / "semantic").glob("*.md"))
        text = notes[0].read_text()
        assert "JWT RS256" in text

    def test_note_contains_entity_links(self, tmp_path: Path) -> None:
        exporter = ObsidianExporter()
        exporter.export([_SEMANTIC_MEMORY], tmp_path)
        notes = list((tmp_path / "Memories" / "semantic").glob("*.md"))
        text = notes[0].read_text()
        # JWT RS256 or api auth should appear as wikilinks
        assert "[[" in text
        assert "## Related" in text

    def test_entity_links_suppressed_by_opt(self, tmp_path: Path) -> None:
        exporter = ObsidianExporter()
        exporter.export([_SEMANTIC_MEMORY], tmp_path, include_entity_links=False)
        notes = list((tmp_path / "Memories" / "semantic").glob("*.md"))
        text = notes[0].read_text()
        assert "## Related" not in text

    def test_obsidian_tags_include_type_and_project(self, tmp_path: Path) -> None:
        exporter = ObsidianExporter()
        exporter.export([_SEMANTIC_MEMORY], tmp_path)
        notes = list((tmp_path / "Memories" / "semantic").glob("*.md"))
        text = notes[0].read_text()
        assert "type/semantic" in text
        assert "project/api" in text

    def test_tags_from_metadata_included(self, tmp_path: Path) -> None:
        exporter = ObsidianExporter()
        exporter.export([_EPISODIC_MEMORY], tmp_path)
        notes = list((tmp_path / "Memories" / "episodic").glob("*.md"))
        text = notes[0].read_text()
        assert "bug" in text
        assert "login" in text

    def test_empty_memories_writes_zero(self, tmp_path: Path) -> None:
        exporter = ObsidianExporter()
        count = exporter.export([], tmp_path)
        assert count == 0

    def test_vault_created_if_not_exists(self, tmp_path: Path) -> None:
        vault = tmp_path / "new_vault"
        exporter = ObsidianExporter()
        exporter.export(_MEMORIES, vault)
        assert vault.is_dir()

    def test_filename_starts_with_id_prefix(self, tmp_path: Path) -> None:
        exporter = ObsidianExporter()
        exporter.export([_SEMANTIC_MEMORY], tmp_path)
        notes = list((tmp_path / "Memories" / "semantic").glob("*.md"))
        assert notes[0].name.startswith("abc12345")

    def test_memories_without_type_go_to_general(self, tmp_path: Path) -> None:
        mem = {**_SEMANTIC_MEMORY, "memory_type": None}
        exporter = ObsidianExporter()
        count = exporter.export([mem], tmp_path)
        assert count == 1
        assert (tmp_path / "Memories" / "general").is_dir()

    def test_index_links_to_notes(self, tmp_path: Path) -> None:
        exporter = ObsidianExporter()
        exporter.export(_MEMORIES, tmp_path)
        index = (tmp_path / "Memory Index.md").read_text()
        assert "[[Memories/" in index


# ---------------------------------------------------------------------------
# ObsidianImporter
# ---------------------------------------------------------------------------


class TestObsidianImporter:
    def _export_then_import(self, tmp_path: Path) -> list[tuple[str, dict[str, str]]]:
        exporter = ObsidianExporter()
        exporter.export(_MEMORIES, tmp_path)
        importer = ObsidianImporter()
        return importer.import_(tmp_path)

    def test_returns_same_count(self, tmp_path: Path) -> None:
        pairs = self._export_then_import(tmp_path)
        assert len(pairs) == 2

    def test_content_is_preserved(self, tmp_path: Path) -> None:
        pairs = self._export_then_import(tmp_path)
        contents = [p[0] for p in pairs]
        assert any("JWT RS256" in c for c in contents)
        assert any("500 error" in c for c in contents)

    def test_related_section_stripped(self, tmp_path: Path) -> None:
        pairs = self._export_then_import(tmp_path)
        for content, _ in pairs:
            assert "## Related" not in content
            assert "[[" not in content

    def test_metadata_roundtrip(self, tmp_path: Path) -> None:
        pairs = self._export_then_import(tmp_path)
        metas = [p[1] for p in pairs]
        semantic_meta = next(m for m in metas if m.get("memory_type") == "semantic")
        assert semantic_meta["project"] == "api"
        assert semantic_meta["scope"] == "auth"

    def test_default_source_applied(self, tmp_path: Path) -> None:
        exporter = ObsidianExporter()
        exporter.export(_MEMORIES, tmp_path)
        # Remove source from one note to simulate hand-written note
        notes = list((tmp_path / "Memories" / "semantic").glob("*.md"))
        text = notes[0].read_text()
        text = "\n".join(
            line for line in text.splitlines() if not line.startswith("source:")
        )
        notes[0].write_text(text)

        importer = ObsidianImporter()
        pairs = importer.import_(tmp_path, default_source="hand-written")
        metas = [p[1] for p in pairs]
        sources = {m.get("source") for m in metas}
        assert "hand-written" in sources

    def test_raises_if_no_memories_dir(self, tmp_path: Path) -> None:
        importer = ObsidianImporter()
        with pytest.raises(FileNotFoundError, match="Memories"):
            importer.import_(tmp_path)

    def test_skips_empty_notes(self, tmp_path: Path) -> None:
        exporter = ObsidianExporter()
        exporter.export(_MEMORIES, tmp_path)
        # Write an empty note
        empty = tmp_path / "Memories" / "semantic" / "empty.md"
        empty.write_text("---\nmemory_type: semantic\n---\n\n")
        importer = ObsidianImporter()
        pairs = importer.import_(tmp_path)
        # Still only 2 real memories (the empty one is skipped)
        assert len(pairs) == 2

    def test_hand_written_note_without_frontmatter(self, tmp_path: Path) -> None:
        """Notes with no frontmatter are imported with empty metadata."""
        exporter = ObsidianExporter()
        exporter.export([], tmp_path)  # creates Memories/ dir + index
        hand = tmp_path / "Memories" / "general" / "hand.md"
        hand.parent.mkdir(parents=True, exist_ok=True)
        hand.write_text("This is a manually written note about Redis caching.\n")
        importer = ObsidianImporter()
        pairs = importer.import_(tmp_path)
        assert len(pairs) == 1
        content, meta = pairs[0]
        assert "Redis" in content
        assert meta["source"] == "obsidian-import"


class TestAVaultComesBackAsItWentOut:
    """What obsidian-export writes around a memory is not part of the memory."""

    DEPLOY: dict[str, Any] = {  # noqa: RUF012
        "id": "aaaaaaaa11111111",
        "content": "Deploys go out on Tuesdays once the JWT smoke test has passed",
        "memory_type": "procedural",
        "project": "ops",
        "scope": "release",
        "tags": "deploy,release-day",
        "source": "copilot",
    }

    def _round_trip(
        self, tmp_path: Path, *memories: dict[str, Any]
    ) -> list[tuple[str, dict[str, str]]]:
        ObsidianExporter().export(list(memories), tmp_path)
        return ObsidianImporter().import_(tmp_path)

    def test_the_text_is_the_text_that_was_stored(self, tmp_path: Path) -> None:
        """Neither the context block nor the links below it belong to it."""
        note = self._round_trip(tmp_path, self.DEPLOY)
        written = next((tmp_path / "Memories").rglob("*.md")).read_text()
        assert "[!info] Context" in written and "## Related" in written

        assert [content for content, _ in note] == [self.DEPLOY["content"]]

    def test_every_memory_of_the_shared_fixture_keeps_its_text(
        self, tmp_path: Path
    ) -> None:
        pairs = self._round_trip(tmp_path, *_MEMORIES)
        assert sorted(content for content, _ in pairs) == sorted(
            m["content"] for m in _MEMORIES
        )

    def test_its_own_tags_come_back_and_the_vaults_do_not(self, tmp_path: Path) -> None:
        ((_, meta),) = self._round_trip(tmp_path, self.DEPLOY)
        assert meta["tags"] == "deploy,release-day"

    def test_a_memory_without_tags_comes_back_without_any(self, tmp_path: Path) -> None:
        ((_, meta),) = self._round_trip(tmp_path, {**self.DEPLOY, "tags": ""})
        assert "tags" not in meta

    def test_the_other_fields_come_back(self, tmp_path: Path) -> None:
        ((_, meta),) = self._round_trip(tmp_path, self.DEPLOY)
        assert meta == {
            "project": "ops",
            "scope": "release",
            "memory_type": "procedural",
            "source": "copilot",
            "tags": "deploy,release-day",
        }

    def test_a_memory_without_a_type_comes_back_without_one(
        self, tmp_path: Path
    ) -> None:
        """ "general" is the folder the exporter puts it in, not a type."""
        untyped = {"id": "cccccccc33333333", "content": "The office closes at six"}
        ((content, meta),) = self._round_trip(tmp_path, untyped)
        assert content == "The office closes at six"
        assert meta == {"source": "obsidian-import"}

    def test_text_with_a_related_heading_of_its_own_is_kept_whole(
        self, tmp_path: Path
    ) -> None:
        text = (
            "Notes from the design review\n\n"
            "## Related work\n\n"
            "The JWT helper already signs requests, see [[auth]] for the rest."
        )
        memory = {**self.DEPLOY, "content": text}
        ((content, _),) = self._round_trip(tmp_path, memory)
        assert content == text

    def test_a_quotation_in_the_text_is_kept(self, tmp_path: Path) -> None:
        text = "Ana said:\n\n> [!info] Context\n> ship it on Friday"
        ((content, _),) = self._round_trip(tmp_path, {**self.DEPLOY, "content": text})
        assert content == text

    def test_what_was_added_to_a_note_in_obsidian_is_kept(self, tmp_path: Path) -> None:
        ObsidianExporter().export([self.DEPLOY], tmp_path)
        note = next((tmp_path / "Memories").rglob("*.md"))
        note.write_text(note.read_text() + "\nRolled back twice in November.\n")

        ((content, _),) = ObsidianImporter().import_(tmp_path)
        assert content == (
            self.DEPLOY["content"] + "\n\nRolled back twice in November."
        )

    def test_a_context_block_that_an_older_import_left_in_the_text_goes_too(
        self, tmp_path: Path
    ) -> None:
        """Releases up to 0.8.0 imported the block as part of the memory, so
        a store may hold such copies.  Exported again, they come back clean."""
        left_over = self.DEPLOY["content"] + (
            "\n\n> [!info] Context\n> **Project:** ops  \n> **Scope:** release"
        )
        ((content, _),) = self._round_trip(
            tmp_path, {**self.DEPLOY, "content": left_over}
        )
        assert content == self.DEPLOY["content"]

    def test_a_note_written_on_windows_is_read_the_same(self, tmp_path: Path) -> None:
        ObsidianExporter().export([self.DEPLOY], tmp_path)
        note = next((tmp_path / "Memories").rglob("*.md"))
        note.write_bytes(note.read_text().replace("\n", "\r\n").encode())

        ((content, meta),) = ObsidianImporter().import_(tmp_path)
        assert content == self.DEPLOY["content"]
        assert meta["tags"] == "deploy,release-day"

    def test_the_agent_a_memory_belongs_to_is_written_and_read(
        self, tmp_path: Path
    ) -> None:
        private = {**self.DEPLOY, "agent_id": "ci-bot"}
        ((_, meta),) = self._round_trip(tmp_path, private)
        assert meta["agent_id"] == "ci-bot"

    def test_a_shared_memory_names_no_agent(self, tmp_path: Path) -> None:
        ((_, meta),) = self._round_trip(tmp_path, {**self.DEPLOY, "agent_id": ""})
        assert "agent_id" not in meta
        assert "agent_id" not in next((tmp_path / "Memories").rglob("*.md")).read_text()
