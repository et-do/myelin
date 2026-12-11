"""GitHub / Git integration — import commit, PR, and issue history as memories.

Reads from a local git repository (via ``git log``) and optionally from the
GitHub API (via the ``gh`` CLI) to ingest commit messages, PR descriptions,
and issue discussions as structured memories.

Each item is converted to a ``(content, metadata)`` pair:

* **Commits** → ``memory_type="episodic"``  (what happened and when)
* **Pull requests** → ``memory_type="semantic"``  (design decisions)
* **Issues** → ``memory_type="semantic"``  (problems / requirements)

Incremental imports are handled via :class:`~myelin.integrations.sync.SyncRegistry`
using commit SHAs / PR/issue numbers as stable identifiers.

CLI
---
::

    myelin github-import <repo>
        [--since DATE]          # e.g. "2025-01-01" or "6 months ago"
        [--branch BRANCH]       # default: current branch
        [--include commits,prs,issues]
        [--project NAME]
        [--scope NAME]
        [--incremental]

Local commits need no credentials.  PR/issue import requires ``gh`` CLI to be
authenticated (``gh auth login``).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .base import Importer

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_GIT_SEP = "\x1e"  # ASCII Record Separator — commits delimited
_GIT_FS = "\x1f"  # ASCII Unit Separator — fields within a commit

# git log format: SHA FS author_name FS author_email FS iso_date FS subject FS body SEP
_GIT_FORMAT = f"%H{_GIT_FS}%an{_GIT_FS}%ae{_GIT_FS}%ai{_GIT_FS}%s{_GIT_FS}%b{_GIT_SEP}"


def _run(cmd: list[str], **kwargs: Any) -> str:
    """Run *cmd* and return stdout, raising RuntimeError on failure."""
    result: subprocess.CompletedProcess[str] = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        **kwargs,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Command {cmd[0]!r} failed"
            f" (exit {result.returncode}): {result.stderr.strip()}"
        )
    return result.stdout


def _gh_available() -> bool:
    return shutil.which("gh") is not None


def _files_changed(repo: Path, sha: str) -> list[str]:
    """Return file paths touched by commit *sha*."""
    out = _run(
        [
            "git",
            "-C",
            str(repo),
            "diff-tree",
            "--no-commit-id",
            "-r",
            "--name-only",
            sha,
        ]
    )
    return [line for line in out.splitlines() if line]


Pair = tuple[str, dict[str, str]]  # a memory's text and its metadata


def _commit_pair(
    repo: Path, fields: list[str], project: str, scope: str, repo_name: str
) -> Pair:
    """The memory of one commit, from the fields of its ``git log`` record."""
    sha, author_name, author_email, date_iso, subject = fields[:5]
    body = fields[5].strip() if len(fields) > 5 else ""
    sha = sha.strip()

    files = _files_changed(repo, sha)
    file_summary = (
        ", ".join(files[:5]) + (f" (+{len(files) - 5} more)" if len(files) > 5 else "")
        if files
        else ""
    )

    lines = [f"commit {sha[:8]} — {subject.strip()}"]
    if body:
        lines.append("")
        lines.append(body)
    lines.append("")
    lines.append(f"Author: {author_name} <{author_email}>")
    lines.append(f"Date:   {date_iso.strip()}")
    if repo_name:
        lines.append(f"Repo:   {repo_name}")
    if file_summary:
        lines.append(f"Files:  {file_summary}")

    tags_parts = ["git", "commit"]
    if repo_name:
        tags_parts.append(repo_name.replace("/", "-"))

    return (
        "\n".join(lines),
        {
            "memory_type": "episodic",
            "source": f"git:{sha[:8]}",
            "project": project or repo_name.split("/")[-1],
            "scope": scope,
            "tags": ",".join(tags_parts),
            "created_at": date_iso.strip(),
        },
    )


def _gh_list(repo: Path, repo_name: str, kind: str, fields: str) -> list[Any]:
    """Every pull request or issue (*kind* ``pr`` or ``issue``) that ``gh`` lists."""
    if not _gh_available():
        raise RuntimeError(
            f"gh CLI is required for {'PR' if kind == 'pr' else kind} import but "
            "was not found on PATH. "
            "Install from https://cli.github.com/ and run 'gh auth login'."
        )
    cmd = ["gh", kind, "list", "--state", "all", "--json", fields, "--limit", "500"]
    if repo_name:
        cmd.extend(["--repo", repo_name])
    items: list[Any] = json.loads(_run(cmd, cwd=str(repo)))
    return items


def _wanted(
    kind: str, item: dict[str, Any], since: str | None, only_ids: frozenset[str] | None
) -> bool:
    """Whether a pull request or issue is asked for and recent enough."""
    if only_ids is not None and f"{kind}:{item['number']}" not in only_ids:
        return False
    created = item.get("createdAt", "")
    return not (since and created and created < since)


def _github_pair(
    kind: str,
    item: dict[str, Any],
    details: list[str],
    closing: tuple[str, str],
    project: str,
    scope: str,
    repo_name: str,
) -> Pair:
    """The memory of one pull request or issue.

    *details* are the lines between the title and the labels; *closing* names
    the line and the field of the date it was merged or closed.
    """
    created = item.get("createdAt", "")
    labels = ", ".join(lbl["name"] for lbl in item.get("labels", []))
    heading = "PR" if kind == "pr" else "Issue"
    lines = [f"{heading} #{item['number']}: {item['title']}", *details]
    if labels:
        lines.append(f"Labels: {labels}")
    lines.append(f"Opened: {created}")
    closing_label, closing_field = closing
    if item.get(closing_field):
        lines.append(f"{closing_label}: {item[closing_field]}")
    body = (item.get("body") or "").strip()
    if body:
        lines.append("")
        lines.append(body)

    tags_parts = ["git", kind]
    if repo_name:
        tags_parts.append(repo_name.replace("/", "-"))
    if labels:
        tags_parts.extend(lbl["name"] for lbl in item.get("labels", []))

    return (
        "\n".join(lines),
        {
            "memory_type": "semantic",
            "source": f"github:{kind}:{item['number']}",
            "project": project or repo_name.split("/")[-1],
            "scope": scope,
            "tags": ",".join(tags_parts),
            "created_at": created,
        },
    )


# ---------------------------------------------------------------------------
# Importer
# ---------------------------------------------------------------------------


class GitHubImporter(Importer):
    """Import git/GitHub history as myelin memories.

    Parameters passed via ``**opts`` to :meth:`import_`:

    since : str, optional
        Limit to items after this date (git ``--since`` format, e.g.
        ``"2025-01-01"`` or ``"6 months ago"``).
    branch : str, optional
        Branch to walk for commits.  Defaults to the repo's current branch.
    include : list[str], optional
        Which item types to import.  Subset of ``["commits", "prs", "issues"]``.
        Defaults to ``["commits"]``.
    project : str, optional
        Project label to attach to all imported memories.
    scope : str, optional
        Scope label to attach to all imported memories.
    only_shas : frozenset[str], optional
        If provided, only import commits whose full SHA is in this set
        (used by ``--incremental`` in the CLI).
    only_ids : frozenset[str], optional
        If provided, only import PRs/issues whose ``"<type>:<number>"`` key
        is in this set (used by ``--incremental``).
    repo_name : str, optional
        Human-readable repo name for metadata (auto-detected from remote if
        omitted).
    """

    def import_(
        self,
        src: Path,
        **opts: Any,
    ) -> list[tuple[str, dict[str, str]]]:
        repo = Path(src).resolve()
        if not (repo / ".git").exists():
            raise ValueError(
                f"{repo} is not a git repository (no .git directory found)"
            )

        include: list[str] = opts.get("include", ["commits"])
        since: str | None = opts.get("since")
        branch: str | None = opts.get("branch")
        project: str = opts.get("project", "")
        scope: str = opts.get("scope", "")
        only_shas: frozenset[str] | None = opts.get("only_shas")
        only_ids: frozenset[str] | None = opts.get("only_ids")
        repo_name: str = opts.get("repo_name", "") or self._detect_repo_name(repo)

        pairs: list[tuple[str, dict[str, str]]] = []

        if "commits" in include:
            pairs.extend(
                self._import_commits(
                    repo, since, branch, project, scope, repo_name, only_shas
                )
            )
        if "prs" in include:
            pairs.extend(
                self._import_prs(repo, since, project, scope, repo_name, only_ids)
            )
        if "issues" in include:
            pairs.extend(
                self._import_issues(repo, since, project, scope, repo_name, only_ids)
            )

        return pairs

    # ---------------------------------------------------------------- commits

    def _import_commits(
        self,
        repo: Path,
        since: str | None,
        branch: str | None,
        project: str,
        scope: str,
        repo_name: str,
        only_shas: frozenset[str] | None,
    ) -> list[tuple[str, dict[str, str]]]:
        cmd = [
            "git",
            "-C",
            str(repo),
            "log",
            f"--format=tformat:{_GIT_FORMAT}",
            "--no-merges",
        ]
        if since:
            cmd.extend(["--since", since])
        if branch:
            cmd.append(branch)

        raw = _run(cmd)
        records = [r for r in raw.split(_GIT_SEP) if r.strip()]

        pairs: list[Pair] = []
        for record in records:
            fields = record.strip().split(_GIT_FS, 5)
            if len(fields) < 5:
                continue
            sha, subject = fields[0].strip(), fields[4]
            if not sha or not subject.strip():
                continue
            if only_shas is not None and sha not in only_shas:
                continue
            pairs.append(_commit_pair(repo, fields, project, scope, repo_name))
        return pairs

    # ---------------------------------------------------------------- PRs

    def _import_prs(
        self,
        repo: Path,
        since: str | None,
        project: str,
        scope: str,
        repo_name: str,
        only_ids: frozenset[str] | None,
    ) -> list[tuple[str, dict[str, str]]]:
        fields = "number,title,body,labels,author,createdAt,mergedAt,state,baseRefName"
        return [
            _github_pair(
                "pr",
                pr,
                [
                    f"State:  {pr.get('state', '')}",
                    f"Author: {pr.get('author', {}).get('login', '')}",
                    f"Base:   {pr.get('baseRefName', '')}",
                ],
                ("Merged", "mergedAt"),
                project,
                scope,
                repo_name,
            )
            for pr in _gh_list(repo, repo_name, "pr", fields)
            if _wanted("pr", pr, since, only_ids)
        ]

    # ---------------------------------------------------------------- issues

    def _import_issues(
        self,
        repo: Path,
        since: str | None,
        project: str,
        scope: str,
        repo_name: str,
        only_ids: frozenset[str] | None,
    ) -> list[tuple[str, dict[str, str]]]:
        fields = "number,title,body,labels,author,createdAt,closedAt,state"
        return [
            _github_pair(
                "issue",
                issue,
                [
                    f"State:  {issue.get('state', '')}",
                    f"Author: {issue.get('author', {}).get('login', '')}",
                ],
                ("Closed", "closedAt"),
                project,
                scope,
                repo_name,
            )
            for issue in _gh_list(repo, repo_name, "issue", fields)
            if _wanted("issue", issue, since, only_ids)
        ]

    # ---------------------------------------------------------------- helpers

    def _detect_repo_name(self, repo: Path) -> str:
        """Infer ``owner/name`` from the git remote URL, falling back to dir name."""
        try:
            remote_url = _run(
                ["git", "-C", str(repo), "remote", "get-url", "origin"]
            ).strip()
            # github.com/owner/repo.git or git@github.com:owner/repo.git
            for prefix in ("https://github.com/", "git@github.com:"):
                if remote_url.startswith(prefix):
                    return remote_url[len(prefix) :].removesuffix(".git")
        except RuntimeError:
            pass
        return repo.name
