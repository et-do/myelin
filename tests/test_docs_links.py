"""Links inside the documentation must lead somewhere.

Checks relative file links and ``#heading`` anchors in the Markdown files
people read on GitHub.  External URLs are not fetched.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = [
    "README.md",
    "CONTRIBUTING.md",
    "docs/architecture.md",
    "examples/README.md",
    ".github/copilot-instructions.md",
]


def _slug(heading: str) -> str:
    """The anchor GitHub gives a heading."""
    text = re.sub(r"`([^`]*)`", r"\1", heading)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[*_]", "", text).strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"\s", "-", text)


def _anchors(path: Path) -> set[str]:
    found: set[str] = set()
    in_code = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            in_code = not in_code
        elif not in_code and (match := re.match(r"#{1,6}\s+(.*)", line)):
            found.add(_slug(match.group(1)))
    return found


# Files of this repository linked by full URL.  The README shows on PyPI too,
# where a relative image path leads nowhere, so its images use these.
_RAW_FILE = re.compile(r"https://raw\.githubusercontent\.com/[^/]+/[^/]+/main/(.+)")


def _links(path: Path) -> list[str]:
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.DOTALL)
    targets = re.findall(r"\]\(([^)\s]+)\)", text)
    targets += re.findall(r'(?:href|src)="([^"]+)"', text)
    return [t for t in targets if not t.startswith(("http://", "https://", "mailto:"))]


def _raw_file_links(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return [m.group(1) for m in _RAW_FILE.finditer(text)]


@pytest.mark.parametrize("doc", DOCS)
def test_relative_links_and_anchors_resolve(doc: str) -> None:
    source = ROOT / doc
    broken = []
    for target in _links(source):
        file_part, _, anchor = target.partition("#")
        dest = (source.parent / file_part).resolve() if file_part else source
        if not dest.exists():
            broken.append(f"{target} (no such file)")
        elif anchor and dest.suffix == ".md" and anchor not in _anchors(dest):
            broken.append(f"{target} (no such heading)")
    assert not broken, f"{doc}: {broken}"


def test_readme_images_exist_and_would_show_on_pypi() -> None:
    """PyPI renders the README but does not host the repository's files."""
    readme = ROOT / "README.md"
    relative_images = re.findall(
        r'<img[^>]+src="(?!https?://)([^"]+)"', readme.read_text()
    )
    assert relative_images == [], "PyPI cannot resolve these image paths"

    linked = [m.split('"')[0] for m in _raw_file_links(readme)]
    assert linked, "expected the README to link its images by full URL"
    missing = [path for path in linked if not (ROOT / path).exists()]
    assert missing == [], f"linked files that do not exist: {missing}"
