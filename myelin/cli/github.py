"""``myelin github-import``: commits, pull requests and issues as memories."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from ..engine import MemoryEngine
from .command import Commands, arg

commands = Commands()


@commands.add(
    "github-import",
    arg("repo", help="Path to the local git repository"),
    arg(
        "--since",
        default="",
        metavar="DATE",
        help="Only import items after this date (e.g. '2025-01-01' or '6 months ago')",
    ),
    arg(
        "--branch",
        default="",
        help="Branch to walk for commits (default: current branch)",
    ),
    arg(
        "--include",
        default="commits",
        metavar="TYPES",
        help="Comma-separated list of item types: commits,prs,issues "
        "(default: commits)",
    ),
    arg("--project", default="", help="Project label for imported memories"),
    arg("--scope", default="", help="Scope label for imported memories"),
    arg(
        "--incremental",
        action="store_true",
        help="Only import commits/items not yet seen since last import",
    ),
    help="Import git commit / PR / issue history as memories",
)
def cmd_github_import(args: argparse.Namespace, engine: MemoryEngine) -> None:
    """Import git commit / PR / issue history from a repository as memories."""
    from ..integrations.github import GitHubImporter

    repo = Path(args.repo).resolve()
    include = [s.strip() for s in args.include.split(",")]
    importer = GitHubImporter()

    # Incremental: filter to only new items via SyncRegistry
    registry = None
    only_shas: frozenset[str] | None = None
    only_ids: frozenset[str] | None = None
    new_shas: list[str] = []
    src_key = str(repo)

    if args.incremental:
        from ..integrations.sync import SyncRegistry

        registry = SyncRegistry(engine.cfg.data_dir / "sync.db")

        if "commits" in include:
            sha_cmd = [
                "git",
                "-C",
                str(repo),
                "log",
                "--no-merges",
                "--format=%H",
            ]
            if args.since:
                sha_cmd.extend(["--since", args.since])
            if args.branch:
                sha_cmd.append(args.branch)
            result = subprocess.run(sha_cmd, capture_output=True, text=True, check=True)
            all_shas = [ln.strip() for ln in result.stdout.splitlines() if ln.strip()]
            new_shas = registry.filter_new_items("github-commits", src_key, all_shas)
            only_shas = frozenset(new_shas)
            unchanged_commits = len(all_shas) - len(new_shas)
        else:
            unchanged_commits = 0

    try:
        pairs = importer.import_(
            repo,
            since=args.since if not args.incremental else None,
            branch=args.branch,
            include=include,
            project=args.project,
            scope=args.scope,
            only_shas=only_shas,
            only_ids=only_ids,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc

    stored = skipped = 0
    for content, meta in pairs:
        store_result = engine.store(
            content,
            project=meta.get("project", ""),
            scope=meta.get("scope", ""),
            memory_type=meta.get("memory_type", ""),
            tags=meta.get("tags", ""),
            source=meta.get("source", ""),
        )
        if store_result.get("status") in {"stored", "updated"}:
            stored += 1
        else:
            skipped += 1

    if registry is not None:
        # Every commit that was read is remembered, also one the store turned
        # down as a duplicate: reading it again would end the same way.
        if new_shas:
            registry.record_items("github-commits", src_key, new_shas)
        suffix = f" ({unchanged_commits} commits already up to date)"
    else:
        suffix = ""

    print(f"Imported {stored} memories ({skipped} skipped) from {repo}{suffix}")
