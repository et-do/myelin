#!/usr/bin/env python3
"""Check that a pull-request title is a commit message release-please can read.

Pull requests are squash-merged and the title becomes the commit message.
release-please builds the release notes from those titles alone and silently
skips one it cannot parse, which is how changes went missing from the 0.3.0
and 0.5.0 notes.

usage: check_pr_title.py "<title>"      (or with PR_TITLE in the environment)
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

CONFIG = Path(__file__).resolve().parent.parent / "release-please-config.json"

# type, optional (scope), optional ! for a breaking change, ": ", subject
_TITLE = re.compile(r"(?P<type>[a-z]+)(\([^()\s]+\))?!?: (?P<subject>\S.*)")


def sections() -> dict[str, str | None]:
    """Commit type -> its heading in the release notes, or None if hidden."""
    config = json.loads(CONFIG.read_text())
    return {
        s["type"]: None if s.get("hidden") else s["section"]
        for s in config["changelog-sections"]
    }


def check(title: str) -> tuple[bool, str]:
    """Whether *title* is acceptable, and what to tell the author."""
    known = sections()
    match = _TITLE.fullmatch(title)
    if match is None:
        return False, (
            f"{title!r} is not of the form 'type: description' "
            f"(for example 'fix: recall ignores the project filter'). "
            f"Types: {', '.join(known)}."
        )
    kind = match["type"]
    if kind not in known:
        return False, f"unknown type {kind!r}. Types: {', '.join(known)}."
    heading = known[kind]
    if heading is None:
        return True, f"'{kind}:' is not listed in the release notes."
    return True, f"Will be listed in the release notes under '{heading}'."


def main() -> int:
    title = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PR_TITLE", "")
    ok, message = check(title)
    if os.environ.get("GITHUB_ACTIONS"):
        print(f"::{'notice' if ok else 'error'} title=PR title::{message}")
    else:
        print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
