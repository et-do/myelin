"""``myelin obsidian-export`` and ``obsidian-import``: an Obsidian vault."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..engine import MemoryEngine
from .command import Commands, arg, existing_folder, folder_to_write

commands = Commands()


def _exported_vault(text: str) -> str:
    """Argument type: a vault as ``obsidian-export`` writes it."""
    if not (Path(existing_folder(text)) / "Memories").is_dir():
        raise argparse.ArgumentTypeError(
            f"{text} has no Memories folder, so obsidian-export did not write it"
        )
    return text


@commands.add(
    "obsidian-export",
    arg("vault", type=folder_to_write, help="Path to the Obsidian vault root"),
    arg("--project", default="", help="Filter by project"),
    arg(
        "--type",
        dest="memory_type",
        default="",
        help="Filter by memory_type (episodic, semantic, procedural, prospective)",
    ),
    arg("--scope", default="", help="Filter by scope"),
    arg(
        "--incremental",
        action="store_true",
        help="Only write memories that are new or changed since last export",
    ),
    help="Export memories to an Obsidian vault directory",
)
def cmd_obsidian_export(args: argparse.Namespace, engine: MemoryEngine) -> None:
    """Export memories to an Obsidian vault."""
    from ..integrations.obsidian import ObsidianExporter

    merged = engine.memories()

    if args.project:
        merged = [m for m in merged if m.get("project") == args.project]
    if args.memory_type:
        merged = [m for m in merged if m.get("memory_type") == args.memory_type]
    if args.scope:
        merged = [m for m in merged if m.get("scope") == args.scope]

    vault = Path(args.vault)
    exporter = ObsidianExporter()

    if args.incremental:
        from ..integrations.sync import SyncRegistry

        registry = SyncRegistry(engine.cfg.data_dir / "sync.db")
        new_memories = registry.filter_for_export("obsidian", vault, merged)
        skip_ids = frozenset(m["id"] for m in merged) - frozenset(
            m["id"] for m in new_memories
        )
        count = exporter.export(merged, vault, skip_ids=skip_ids)
        registry.record_exports("obsidian", vault, new_memories)
        print(
            f"Exported {len(merged)} memories to {vault}/"
            f" ({count} written, {len(skip_ids)} unchanged)"
        )
    else:
        count = exporter.export(merged, vault)
        print(f"Exported {count} memories to {vault}/")


@commands.add(
    "obsidian-import",
    arg("vault", type=_exported_vault, help="Path to the Obsidian vault root"),
    arg(
        "--source",
        default="obsidian-import",
        help="Source label for imported memories (default: obsidian-import)",
    ),
    arg(
        "--incremental",
        action="store_true",
        help="Only import files that are new or changed since last import",
    ),
    help="Import memories from an Obsidian vault directory",
)
def cmd_obsidian_import(args: argparse.Namespace, engine: MemoryEngine) -> None:
    """Import memories from an Obsidian vault."""
    from ..integrations.obsidian import ObsidianImporter

    vault = Path(args.vault)
    importer = ObsidianImporter()

    registry = None
    new_files: list[Path] = []
    if args.incremental:
        from ..integrations.sync import SyncRegistry

        registry = SyncRegistry(engine.cfg.data_dir / "sync.db")
        memories_root = vault / "Memories"
        all_files = (
            sorted(memories_root.rglob("*.md")) if memories_root.exists() else []
        )
        new_files = registry.filter_for_import("obsidian", vault, all_files)
        unchanged = len(all_files) - len(new_files)
        pairs = importer.import_(
            vault, only_files=frozenset(new_files), default_source=args.source
        )
    else:
        pairs = importer.import_(vault, default_source=args.source)

    stored = skipped = 0
    for content, meta in pairs:
        result = engine.store(
            content,
            project=meta.get("project", ""),
            scope=meta.get("scope", ""),
            memory_type=meta.get("memory_type", ""),
            language=meta.get("language", ""),
            tags=meta.get("tags", ""),
            source=meta.get("source", args.source),
            agent_id=meta.get("agent_id", ""),
        )
        if result.get("status") in {"stored", "updated"}:
            stored += 1
        else:
            skipped += 1

    if registry is not None:
        registry.record_imports("obsidian", vault, new_files)
        print(
            f"Imported {stored} memories ({skipped} skipped) from {vault}/"
            f" ({unchanged} files unchanged)"
        )
    else:
        print(f"Imported {stored} memories ({skipped} skipped) from {vault}/")
