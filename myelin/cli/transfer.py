"""The commands that write memories to files and read them back.

JSON (``export``, ``import``), one Markdown file per memory (``export-md``,
``import-md``) and whatever a folder holds (``ingest``).  The Obsidian vault
and git history have modules of their own.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from ..engine import MemoryEngine
from .command import (
    Commands,
    arg,
    existing_file,
    existing_folder,
    existing_path,
    file_to_write,
    folder_to_write,
)

commands = Commands()


@commands.add(
    "export",
    arg(
        "output",
        nargs="?",
        default="-",
        type=file_to_write,
        help="Output file (default: stdout)",
    ),
    help="Export memories to JSON",
)
def cmd_export(args: argparse.Namespace, engine: MemoryEngine) -> None:
    export_data = engine.memories()

    output = args.output
    if output == "-":
        print(json.dumps(export_data, indent=2, default=str))
    else:
        with open(output, "w") as f:
            json.dump(export_data, f, indent=2, default=str)
        print(f"Exported {len(export_data)} memories to {output}")


def _exported(path: str) -> list[dict[str, Any]]:
    """The memories in a file that ``myelin export`` wrote; exits if it is not one."""
    try:
        with open(path) as f:
            data = json.load(f)
    except ValueError:  # not JSON, or not text at all
        data = None
    if not isinstance(data, list) or not all(isinstance(mem, dict) for mem in data):
        print(
            f"{path} is not a list of memories as `myelin export` writes it.",
            file=sys.stderr,
        )
        sys.exit(1)
    return data


@commands.add(
    "import",
    arg("input", type=existing_file, help="JSON file to import"),
    help="Import memories from JSON",
)
def cmd_import(args: argparse.Namespace, engine: MemoryEngine) -> None:
    stored = 0
    skipped = 0
    for mem in _exported(args.input):
        content = mem.get("content", "")
        if not content:
            skipped += 1
            continue
        result = engine.store(
            content,
            project=mem.get("project", ""),
            scope=mem.get("scope", ""),
            memory_type=mem.get("memory_type", ""),
            language=mem.get("language", ""),
            tags=mem.get("tags", ""),
            source=mem.get("source", "import"),
            agent_id=mem.get("agent_id", ""),
        )
        if result.get("status") == "stored":
            stored += 1
        else:
            skipped += 1

    print(f"Imported {stored} memories ({skipped} skipped).")


@commands.add(
    "export-md",
    arg("output_dir", type=folder_to_write, help="Directory to write .md files into"),
    arg(
        "--incremental",
        action="store_true",
        help="Only write memories that are new or changed since last export",
    ),
    help="Export memories as Markdown files with YAML frontmatter",
)
def cmd_export_md(args: argparse.Namespace, engine: MemoryEngine) -> None:
    """Export memories as individual Markdown files with YAML frontmatter."""
    memories = engine.memories()

    out_dir = args.output_dir
    out_path = Path(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # Incremental: build set of IDs that need (re)writing
    skip_ids: set[str] = set()
    if args.incremental:
        from ..integrations.sync import SyncRegistry

        registry = SyncRegistry(engine.cfg.data_dir / "sync.db")
        to_write = {
            m["id"] for m in registry.filter_for_export("export-md", out_path, memories)
        }
        skip_ids = {m["id"] for m in memories} - to_write

    meta_fields = (
        "project",
        "scope",
        "language",
        "memory_type",
        "source",
        "tags",
        "agent_id",
    )
    count = unchanged = 0
    written_mems: list[dict[str, Any]] = []
    for mem in memories:
        mid = mem["id"]
        if mid in skip_ids:
            unchanged += 1
            continue

        # Build YAML frontmatter — only non-empty fields
        fm_lines = [f"id: {mid}"]
        for key in meta_fields:
            val = mem.get(key)
            if val:
                fm_lines.append(f"{key}: {val}")
        if mem.get("created_at"):
            fm_lines.append(f"created_at: {mem['created_at']}")

        frontmatter = "---\n" + "\n".join(fm_lines) + "\n---\n\n"
        filename = os.path.join(out_dir, f"{mid}.md")
        with open(filename, "w", encoding="utf-8") as f:
            f.write(frontmatter + mem["content"])
        count += 1
        written_mems.append(mem)

    if args.incremental:
        registry.record_exports("export-md", out_path, written_mems)
        suffix = f" ({count} written, {unchanged} unchanged)"
    else:
        suffix = ""
    print(f"Exported {count + unchanged} memories to {out_dir}/{suffix}")


@commands.add(
    "import-md",
    arg("input_dir", type=existing_folder, help="Directory containing .md files"),
    arg(
        "--source",
        default="import-md",
        help="Source label for imported memories (default: import-md)",
    ),
    arg(
        "--incremental",
        action="store_true",
        help="Only import files that are new or changed since last import",
    ),
    help="Import memories from a directory of Markdown files",
)
def cmd_import_md(args: argparse.Namespace, engine: MemoryEngine) -> None:
    """Import memories from a directory of Markdown files with YAML frontmatter."""
    from ..integrations import frontmatter

    md_dir = args.input_dir
    md_path = Path(md_dir)
    files = sorted(f for f in os.listdir(md_dir) if f.endswith(".md"))
    if not files:
        print(f"No .md files found in {md_dir}")
        return

    # Incremental: filter to only new/changed files
    registry = None
    skip_paths: frozenset[Path] = frozenset()
    new_files_for_record: list[Path] = []
    if args.incremental:
        from ..integrations.sync import SyncRegistry

        registry = SyncRegistry(engine.cfg.data_dir / "sync.db")
        all_paths = [md_path / f for f in files]
        new_paths = registry.filter_for_import("import-md", md_path, all_paths)
        skip_paths = frozenset(all_paths) - frozenset(new_paths)
        new_files_for_record = new_paths

    stored = skipped = unchanged = 0
    for fname in files:
        path = md_path / fname
        if path in skip_paths:
            unchanged += 1
            continue
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()

        meta, body = frontmatter.read(text)
        body = body.strip()
        if not body:
            skipped += 1
            continue

        result = engine.store(
            body,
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
        registry.record_imports("import-md", md_path, new_files_for_record)
        suffix = f" ({unchanged} files unchanged)"
    else:
        suffix = ""
    print(f"Imported {stored} memories ({skipped} skipped) from {md_dir}/{suffix}")


@commands.add(
    "ingest",
    arg("path", type=existing_path, help="File or directory to ingest"),
    arg("--project", default="", help="Default project tag"),
    arg("--scope", default="", help="Default scope tag"),
    arg("--source", default="ingest", help="Source label (default: ingest)"),
    arg(
        "--no-recursive",
        action="store_true",
        help="Do not recurse into subdirectories",
    ),
    help="Bulk-load memories from a file or directory",
)
def cmd_ingest(args: argparse.Namespace, engine: MemoryEngine) -> None:
    result = engine.ingest(
        args.path,
        project=args.project or "",
        scope=args.scope or "",
        source=args.source or "ingest",
        recursive=not args.no_recursive,
    )
    print(
        f"Ingested: {result['stored']} stored, "
        f"{result['skipped']} skipped"
        + (f", {len(result['errors'])} errors" if result["errors"] else "")
    )
    for err in result["errors"]:
        print(f"  ERROR: {err}", file=sys.stderr)
