"""The agent instructions in the README and the ones this repository uses.

The README tells people what to paste into their own instructions file, and
``.github/copilot-instructions.md`` is that advice applied here.  They used to
be two copies edited separately, and the second one went out of date.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _readme_block() -> str:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("### Agent Instructions", 1)[1]
    match = re.search(r"```markdown\n(.*?)\n```", section, flags=re.DOTALL)
    assert match is not None, "README has no instructions block"
    return match.group(1)


def test_this_repository_uses_the_block_the_readme_recommends() -> None:
    own = (ROOT / ".github" / "copilot-instructions.md").read_text(encoding="utf-8")
    assert _readme_block() in own


def test_the_claude_example_carries_the_same_block() -> None:
    example = (ROOT / "examples" / "CLAUDE.md.example").read_text(encoding="utf-8")
    assert _readme_block() in example


def test_block_only_names_tools_and_parameters_that_exist() -> None:
    """A renamed tool or parameter must not survive in the advice."""
    import inspect

    from myelin import mcp as server

    block = _readme_block()
    # Everything the block writes as `code` is a tool, a parameter of
    # `store`, or one of the values quoted below.
    values = {"rejected", "pinned", "overwrite=true"}
    store_parameters = set(inspect.signature(server.store).parameters)
    for name in set(re.findall(r"`([^`]+)`", block)) - values:
        is_tool = callable(getattr(server, name, None))
        assert is_tool or name in store_parameters, (
            f"`{name}` is not a tool or parameter"
        )
    assert "overwrite" in store_parameters
