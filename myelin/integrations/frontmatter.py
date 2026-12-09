"""Reading the header of a Markdown note.

A note may begin with a block of ``key: value`` lines between two ``---``
lines (YAML frontmatter).  :func:`read` returns those fields and the text
below the block.

It reads what Myelin and Obsidian write, not all of YAML: one value per line,
quoted or not, and a list either on the line (``tags: a, b`` or ``[a, b]``)
or as one ``- item`` line each.  A list comes back joined with commas, which
is how Myelin keeps tags.
"""

from __future__ import annotations

import re

_BLOCK_RE = re.compile(r"\A---\n(.*?)\n---\n?", re.DOTALL)
# The value ends with its line: a key with nothing after the colon has none.
_FIELD_RE = re.compile(r"^(\w+)[ \t]*:[ \t]*(.*)$")
_ITEM_RE = re.compile(r"^[ \t]*-[ \t]+(.*)$")


def read(text: str) -> tuple[dict[str, str], str]:
    """Return the header fields of *text* that have a value, and its body.

    Keys are in lower case.  Without a header there are no fields and the
    body is the whole text.  Line ends are those of Unix either way.
    """
    text = text.replace("\r\n", "\n")
    block = _BLOCK_RE.match(text)
    if block is None:
        return {}, text
    fields: dict[str, str] = {}
    key = ""
    for line in block.group(1).split("\n"):
        field = _FIELD_RE.match(line)
        if field:
            key = field.group(1).lower()
            fields[key] = _value(field.group(2))
            continue
        item = _ITEM_RE.match(line)
        if item and key:
            fields[key] = ",".join(filter(None, [fields[key], _plain(item.group(1))]))
    return {key: value for key, value in fields.items() if value}, text[block.end() :]


def _value(written: str) -> str:
    written = written.strip()
    if written.startswith("[") and written.endswith("]"):
        items = (_plain(item) for item in written[1:-1].split(","))
        return ",".join(item for item in items if item)
    return _plain(written)


def _plain(written: str) -> str:
    """*written* without the quotes around it."""
    written = written.strip()
    if len(written) >= 2 and written[0] == written[-1] and written[0] in "\"'":
        return written[1:-1]
    return written
