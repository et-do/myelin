"""The agent instructions in the README and the ones this repository uses.

The README holds the block people paste into their own instructions file.
``examples/`` has it as ready-made files for other projects, and
``.github/copilot-instructions.md`` is that advice applied to this repository.
Separate copies went out of date before, so these tests tie them together.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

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


@pytest.mark.parametrize(
    "example", ["CLAUDE.md.example", "copilot-instructions.md.example"]
)
def test_the_examples_for_other_projects_carry_the_same_block(example: str) -> None:
    text = (ROOT / "examples" / example).read_text(encoding="utf-8")
    assert _readme_block() in text
    # An example is for someone else's project: it must not name this one.
    assert 'project="myapp"' in text
    assert 'project="myelin"' not in text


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
