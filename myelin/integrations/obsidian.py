"""Obsidian vault integration — export and import myelin memories.

Export layout
-------------
Given ``--vault /path/to/vault``, the exporter writes::

    vault/
    ├── Memory Index.md          # overview note linking all memories
    └── Memories/
        ├── episodic/
        │   └── <id8>-<slug>.md
        ├── semantic/
        │   └── <id8>-<slug>.md
        └── …

Each note contains YAML frontmatter (``id``, ``tags``, ``project``, …, and
``agent_id`` when the memory belongs to one agent)
followed by the memory content and, when consolidation entities are
available, a ``## Related`` section with ``[[entity]]`` wikilinks.  These
wikilinks are what drive Obsidian's graph-view clustering.

Import layout
-------------
The importer scans ``vault/Memories/**/*.md`` (any depth) and returns
``(content, metadata)`` pairs ready for ``MemoryEngine.store``.  A note the
exporter wrote comes back as the memory it was written from: the context
block and the ``## Related`` links below the text, the tags that place the
note in the vault and the ``general`` folder name are the exporter's, and
are left out.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..store.consolidation import extract_entities
from . import frontmatter
from .base import Exporter, Importer

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_UNSAFE_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_SPACE_RE = re.compile(r"\s+")


def _slugify(text: str, max_len: int = 48) -> str:
    """Return a filesystem-safe slug from *text*."""
    slug = _UNSAFE_RE.sub("", text.strip())
    slug = _SPACE_RE.sub("-", slug).strip("-")
    return slug[:max_len]


def _first_line(content: str) -> str:
    """Return the first non-empty line of *content*."""
    for line in content.splitlines():
        line = line.strip()
        if line:
            return line
    return "Untitled"


def _yaml_str(value: str) -> str:
    """Quote *value* for YAML if it contains special characters."""
    if any(c in value for c in ('"', "'", ":", "#", "\n")):
        escaped = value.replace('"', "'")
        return f'"{escaped}"'
    return value


# ---------------------------------------------------------------------------
# Exporter
# ---------------------------------------------------------------------------


Memory = dict[str, Any]
# Where the note of each memory is, and its title: id -> (link, title).
NoteRefs = dict[str, tuple[str, str]]


def _grouped(
    memories: list[Memory], field: str, missing: str = ""
) -> dict[str, list[Memory]]:
    """*memories* by the value of *field*, in the order they came.

    A memory without the field goes under *missing*; with nothing given for
    that, it is left out.
    """
    groups: dict[str, list[Memory]] = {}
    for m in memories:
        value = str(m.get(field) or missing)
        if value:
            groups.setdefault(value, []).append(m)
    return groups


def _links(
    memories: list[Memory],
    note_refs: NoteRefs,
    mark: Callable[[Memory], str] = lambda m: "",
) -> list[str]:
    """One list item per memory that has a note, linking to the note."""
    lines = []
    for m in memories:
        ref = note_refs.get(str(m.get("id", "")))
        if ref:
            rel_link, title = ref
            lines.append(f"- [[{rel_link}|{title[:60]}]]" + mark(m))
    return lines


def _type_mark(m: Memory) -> str:
    mt = str(m.get("memory_type") or "")
    return f" `{mt}`" if mt else ""


def _scope_mark(m: Memory) -> str:
    sc = str(m.get("scope") or "")
    return f" _{sc}_" if sc else ""


def _note(m: Memory, mtype: str, title: str, include_entity_links: bool) -> str:
    """The note of one memory: its header, its text, and what leads from it."""
    content = str(m.get("content", ""))
    project = str(m.get("project") or "")
    scope = str(m.get("scope") or "")
    raw_tags = str(m.get("tags") or "")

    body_parts = [content]

    # Context callout (project + scope header)
    if project or scope:
        ctx_parts = []
        if project:
            ctx_parts.append(f"**Project:** {project}")
        if scope:
            ctx_parts.append(f"**Scope:** {scope}")
        if raw_tags:
            ctx_parts.append(f"**Tags:** {raw_tags}")
        body_parts.append("\n> [!info] Context\n> " + "  \n> ".join(ctx_parts))

    if include_entity_links:
        entities = extract_entities(content)
        if entities:
            body_parts.append("\n## Related\n")
            body_parts.append(" ".join(f"[[{e}]]" for e in sorted(set(entities))))

    header = _note_header(m, mtype, title)
    return "\n".join(header) + "\n\n" + "\n".join(body_parts) + "\n"


def _note_header(m: Memory, mtype: str, title: str) -> list[str]:
    """The YAML frontmatter of a memory's note, line by line."""
    project = str(m.get("project") or "")
    scope = str(m.get("scope") or "")
    source = str(m.get("source") or "")
    agent_id = str(m.get("agent_id") or "")
    created_at = str(m.get("created_at") or "")
    last_accessed = str(m.get("last_accessed") or "")
    access_count = m.get("access_count", 0)

    tags = ["myelin", f"type/{mtype}"]
    if project:
        tags.append(f"project/{project}")
    if scope:
        tags.append(f"scope/{scope}")
    tags += [t.strip() for t in str(m.get("tags") or "").split(",") if t.strip()]

    fm: list[str] = ["---", f"id: {m.get('id', '')}", f"title: {_yaml_str(title)}"]
    fm.append("tags:")
    fm += [f"  - {tag}" for tag in tags]
    if project:
        fm.append(f"project: {_yaml_str(project)}")
    if scope:
        fm.append(f"scope: {_yaml_str(scope)}")
    fm.append(f"memory_type: {mtype}")
    if source:
        fm.append(f"source: {source}")
    if agent_id:  # a memory of one agent; a shared one has none
        fm.append(f"agent_id: {_yaml_str(agent_id)}")
    if created_at:
        fm.append(f"created_at: {_yaml_str(created_at)}")
    if last_accessed:
        fm.append(f"last_accessed: {_yaml_str(last_accessed)}")
    if access_count:
        fm.append(f"access_count: {access_count}")
    fm.append("---")
    return fm


def _project_page(name: str, memories: list[Memory], note_refs: NoteRefs) -> str:
    """The page of one project: its memories, scope by scope."""
    by_scope = _grouped(memories, "scope", "_general")
    by_type = _grouped(memories, "memory_type", "general")
    type_summary = ", ".join(f"{len(by_type[mt])} {mt}" for mt in sorted(by_type))

    lines = [
        "---",
        f"project: {_yaml_str(name)}",
        "tags:",
        "  - myelin",
        f"  - project/{_slugify(name)}",
        "---",
        "",
        f"# {name}",
        "",
        f"> {len(memories)} memories — {type_summary}",
        "",
    ]
    for sc in sorted(by_scope):
        display_sc = sc if sc != "_general" else "General"
        lines.append(f"\n## {display_sc}\n")
        lines += _links(by_scope[sc], note_refs, _type_mark)
    return "\n".join(lines) + "\n"


def _scope_page(name: str, memories: list[Memory], note_refs: NoteRefs) -> str:
    """The page of one scope: its memories, project by project."""
    by_project = _grouped(memories, "project", "_none")

    lines = [
        "---",
        f"scope: {_yaml_str(name)}",
        "tags:",
        "  - myelin",
        f"  - scope/{_slugify(name)}",
        "---",
        "",
        f"# Scope: {name}",
        "",
        f"> {len(memories)} memories",
        "",
    ]
    for pj in sorted(by_project):
        display_pj = pj if pj != "_none" else "No project"
        lines.append(f"\n## {display_pj}\n")
        lines += _links(by_project[pj], note_refs)
    return "\n".join(lines) + "\n"


def _index_page(
    written: int,
    by_type: dict[str, list[Memory]],
    by_project: dict[str, list[Memory]],
    by_scope: dict[str, list[Memory]],
    note_refs: NoteRefs,
) -> str:
    """The note at the root of the vault: counts, then every memory."""
    lines = [
        "---",
        "tags:",
        "  - myelin",
        "  - index",
        "---",
        "",
        "# Myelin Memory Index",
        "",
        f"Exported **{written}** memories across **{len(by_project)}** projects "
        f"and **{len(by_type)}** memory types.",
        "",
    ]

    # Stats table
    if by_type:
        lines += ["## By Type", "", "| Type | Count |", "| --- | --- |"]
        lines += [f"| {mt} | {len(by_type[mt])} |" for mt in sorted(by_type)]
        lines.append("")

    if by_project:
        lines += ["## By Project", ""]
        lines += [
            f"- [[Projects/{_slugify(name)}|{name}]] ({len(by_project[name])} memories)"
            for name in sorted(by_project)
        ]
        lines.append("")

    if by_scope:
        lines += ["## By Scope", ""]
        lines += [
            f"- [[Scopes/{_slugify(sc)}|{sc}]] ({len(by_scope[sc])} memories)"
            for sc in sorted(by_scope)
        ]
        lines.append("")

    # Full listing grouped by project → memory_type
    lines += ["## All Memories", ""]
    if by_project:
        for name in sorted(by_project):
            lines.append(f"\n### {name}\n")
            of_type = _grouped(by_project[name], "memory_type", "general")
            for mt in sorted(of_type):
                lines.append(f"\n#### {mt.title()}\n")
                lines += _links(of_type[mt], note_refs, _scope_mark)
    else:
        # No projects — fall back to type grouping
        for mtype in sorted(by_type):
            lines.append(f"\n### {mtype.title()}\n")
            lines += _links(by_type[mtype], note_refs)
    return "\n".join(lines) + "\n"


class ObsidianExporter(Exporter):
    """Export myelin memories to an Obsidian vault directory.

    Each memory becomes an individual Markdown note with YAML frontmatter
    and optional entity wikilinks.  A page per project, a page per scope and
    an index note at the vault root link to the notes.
    """

    def export(
        self,
        memories: list[dict[str, Any]],
        dest: Path,
        **opts: Any,
    ) -> int:
        """Write *memories* into the Obsidian vault at *dest*.

        Parameters
        ----------
        memories:
            Merged memory dicts (``id``, ``content``, plus metadata).
        dest:
            Vault root directory.  Created if it does not exist.
        **opts:
            ``include_entity_links`` (bool, default true) and ``skip_ids``:
            ids of memories whose note is on disk already and is not
            written again, though the index pages still link to it.

        Returns
        -------
        int
            Number of notes written.
        """
        include_entity_links: bool = opts.get("include_entity_links", True)
        skip_ids: frozenset[str] = frozenset(opts.get("skip_ids", ()))

        dest.mkdir(parents=True, exist_ok=True)
        memories_root = dest / "Memories"
        memories_root.mkdir(exist_ok=True)

        by_type = _grouped(memories, "memory_type", "general")
        by_project = _grouped(memories, "project")
        by_scope = _grouped(memories, "scope")

        written = 0
        note_refs: NoteRefs = {}
        for mtype in sorted(by_type):
            type_dir = memories_root / mtype
            type_dir.mkdir(exist_ok=True)

            for m in by_type[mtype]:
                mid = str(m.get("id", ""))
                content = str(m.get("content", ""))
                if not content:
                    continue

                title = _first_line(content)
                slug = _slugify(title)
                fname = f"{mid[:8]}-{slug}.md" if slug else f"{mid[:8]}.md"
                # Registered whether written or not: the index pages link to it.
                note_refs[mid] = (f"Memories/{mtype}/{fname[:-3]}", title)

                if mid in skip_ids:
                    continue  # file already up to date on disk

                note = _note(m, mtype, title, include_entity_links)
                (type_dir / fname).write_text(note, encoding="utf-8")
                written += 1

        if by_project:
            proj_dir = dest / "Projects"
            proj_dir.mkdir(exist_ok=True)
            for name in sorted(by_project):
                page = _project_page(name, by_project[name], note_refs)
                (proj_dir / f"{_slugify(name)}.md").write_text(page, encoding="utf-8")

        if by_scope:
            scope_dir = dest / "Scopes"
            scope_dir.mkdir(exist_ok=True)
            for name in sorted(by_scope):
                page = _scope_page(name, by_scope[name], note_refs)
                (scope_dir / f"{_slugify(name)}.md").write_text(page, encoding="utf-8")

        index = _index_page(written, by_type, by_project, by_scope, note_refs)
        (dest / "Memory Index.md").write_text(index, encoding="utf-8")

        return written


# ---------------------------------------------------------------------------
# Importer
# ---------------------------------------------------------------------------

_META_FIELDS = ("project", "scope", "language", "memory_type", "source", "agent_id")

# What the exporter writes below a memory's text.  Only these exact shapes
# are taken out: a memory may have a "## Related work" heading or a quotation
# of its own, and a note may have been added to in Obsidian.
_CONTEXT_RE = re.compile(
    r"\n*^> \[!info\] Context\n(?:> \*\*(?:Project|Scope|Tags):\*\* .*\n?)+\n*",
    re.MULTILINE,
)
_LINKS_RE = re.compile(
    r"\n*^## Related\n+(?:\[\[[^\]\n]+\]\] ?)+[ \t]*$\n*", re.MULTILINE
)


class ObsidianImporter(Importer):
    """Import myelin memories from an Obsidian vault directory.

    Scans ``vault/Memories/**/*.md`` and returns ``(content, metadata)``
    pairs.  What :class:`ObsidianExporter` wrote around a memory (the context
    block, the entity links, the vault's own tags) is not part of the pair.

    Notes written by hand (not by the exporter) are also supported as long as
    they reside under ``vault/Memories/`` and optionally carry frontmatter
    with any of the recognised metadata fields.
    """

    def import_(
        self,
        src: Path,
        **opts: Any,
    ) -> list[tuple[str, dict[str, str]]]:
        """Import from the Obsidian vault at *src*.

        Parameters
        ----------
        src:
            Vault root directory.
        **opts:
            ``default_source`` (str, default ``"obsidian-import"``) — value
            used for the ``source`` metadata field when the note has none.

        Returns
        -------
        list[tuple[str, dict[str, str]]]
            ``(content, metadata_kwargs)`` pairs.
        """
        default_source: str = str(opts.get("default_source", "obsidian-import"))
        only_files: frozenset[Path] | None = (
            frozenset(opts["only_files"]) if "only_files" in opts else None
        )

        memories_root = src / "Memories"
        if not memories_root.exists():
            raise FileNotFoundError(f"No 'Memories/' directory found in vault: {src}")

        results: list[tuple[str, dict[str, str]]] = []
        for md_file in sorted(memories_root.rglob("*.md")):
            if only_files is not None and md_file not in only_files:
                continue  # incremental: skip unchanged files
            text = md_file.read_text(encoding="utf-8", errors="replace")
            fields, body = frontmatter.read(text)
            body = _LINKS_RE.sub("\n\n", body)
            body = _CONTEXT_RE.sub("\n\n", body).strip()
            if not body:
                continue

            # "general" is the folder of the memories without a type.
            if fields.get("memory_type") == "general":
                del fields["memory_type"]
            meta = {key: fields[key] for key in _META_FIELDS if fields.get(key)}
            tags = _own_tags(fields)
            if tags:
                meta["tags"] = tags
            meta.setdefault("source", default_source)

            results.append((body, meta))

        return results


def _own_tags(fields: dict[str, str]) -> str:
    """The tags of the memory, without those that place its note in the vault."""
    of_the_vault = {
        "myelin",
        f"type/{fields.get('memory_type') or 'general'}",
        f"project/{fields.get('project', '')}",
        f"scope/{fields.get('scope', '')}",
    }
    tags = (tag.strip() for tag in fields.get("tags", "").split(","))
    return ",".join(tag for tag in tags if tag and tag not in of_the_vault)
