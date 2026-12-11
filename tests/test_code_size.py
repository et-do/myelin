"""No module of the package grows past the longest one there is today.

Ruff limits the length and the complexity of a function (``pyproject.toml``)
but has no rule for the length of a module.  The limit is the worst value of
9 Dec 2026, not a goal.  It only goes down: when the module that sets it is
split, lower it to the next longest.
"""

from __future__ import annotations

from pathlib import Path

MAX_LINES = 760  # myelin/engine.py (758); next: myelin/recall/pipeline.py (725)

PACKAGE = Path(__file__).parent.parent / "myelin"


def test_no_module_is_longer_than_the_longest_one_today() -> None:
    too_long = {
        str(path.relative_to(PACKAGE.parent)): lines
        for path in sorted(PACKAGE.rglob("*.py"))
        if (lines := len(path.read_text(encoding="utf-8").splitlines())) > MAX_LINES
    }
    assert not too_long, (
        f"longer than {MAX_LINES} lines: {too_long}. "
        "Split the module instead of raising the limit."
    )
