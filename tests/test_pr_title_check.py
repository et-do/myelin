"""Tests for the pull-request title check (.github/check_pr_title.py)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / ".github" / "check_pr_title.py"


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_pr_title", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestAccepted:
    @pytest.mark.parametrize(
        "title",
        [
            "feat: add TTL-based memory expiration",
            "fix(recall): keep the project filter in temporal queries",
            "feat!: store dates in local time",
            "fix(store)!: reject empty content",
            "chore(deps): bump the uv group with 4 updates",
            "chore(main): release 0.6.1",
            "ci: split the regression gate over parallel jobs",
        ],
    )
    def test_conventional_titles_pass(self, checker: ModuleType, title: str) -> None:
        ok, _ = checker.check(title)
        assert ok

    def test_every_type_release_please_knows_is_accepted(
        self, checker: ModuleType
    ) -> None:
        config = json.loads((ROOT / "release-please-config.json").read_text())
        for section in config["changelog-sections"]:
            ok, message = checker.check(f"{section['type']}: do something")
            assert ok, message

    def test_says_where_a_listed_type_appears(self, checker: ModuleType) -> None:
        _, message = checker.check("fix: recall ignores the project filter")
        assert "Bug Fixes" in message

    def test_says_when_a_type_is_hidden(self, checker: ModuleType) -> None:
        _, message = checker.check("chore: tidy the plan")
        assert "not listed" in message


class TestRejected:
    @pytest.mark.parametrize(
        "title",
        [
            "Fix: recall ignores the project filter",  # capitalised type
            "feature: add expiry",  # not a type release-please knows
            "fix:recall ignores the project filter",  # no space after the colon
            "fix recall ignores the project filter",  # no colon
            "fix: ",  # nothing after the type
            "Update README.md",
            "",
        ],
    )
    def test_titles_release_please_would_skip_fail(
        self, checker: ModuleType, title: str
    ) -> None:
        ok, message = checker.check(title)
        assert not ok
        assert "feat" in message  # the message lists the valid types


class TestCommandLine:
    def _run(self, title: str, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT)],
            env={**os.environ, "PR_TITLE": title, **env},
            capture_output=True,
            text=True,
            check=False,
        )

    def test_exit_code_follows_the_title(self) -> None:
        assert self._run("fix: something real").returncode == 0
        assert self._run("something vague").returncode == 1

    def test_annotates_the_run_on_github(self) -> None:
        bad = self._run("something vague", GITHUB_ACTIONS="true")
        assert bad.stdout.startswith("::error title=PR title::")
        good = self._run("docs: explain backups", GITHUB_ACTIONS="true")
        assert good.stdout.startswith("::notice title=PR title::")
