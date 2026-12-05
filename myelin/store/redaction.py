"""Find credentials in text and blank them out.

Agents see terminals, environment files and pasted configuration, and store
what they judge worth remembering.  A credential that reaches the store stays
on disk in plain text and comes back in later recalls, possibly in the
context of a different tool.  The store therefore blanks out anything that
looks like a credential before the text is embedded or written.

The patterns favour precision over coverage.  Each one matches either a
token format that is recognisable on its own (a GitHub token, a private key
block) or a value that the text itself labels as a secret (``password=...``).
Prose about secrets, hashes, UUIDs and placeholders such as ``${API_KEY}``
are left alone.  This catches the common accidents; it is not a guarantee
that no secret is ever stored, and it does not look for personal data.
"""

from __future__ import annotations

import re
from collections.abc import Callable

# (kind, pattern, group to blank out; 0 = the whole match)
_PATTERNS: list[tuple[str, re.Pattern[str], int]] = [
    (
        "private-key",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
            r"(?:.*?-----END [A-Z ]*PRIVATE KEY-----|[A-Za-z0-9+/=\s]+)",
            re.DOTALL,
        ),
        0,
    ),
    ("aws-access-key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), 0),
    (
        "github-token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})"),
        0,
    ),
    ("gitlab-token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}"), 0),
    ("slack-token", re.compile(r"\bxox[abeprs]-[A-Za-z0-9-]{10,}"), 0),
    (
        "api-key",
        re.compile(
            r"\b(?:"
            r"sk-[A-Za-z0-9_-]{20,}"  # OpenAI, Anthropic and others
            r"|[rs]k_(?:live|test)_[0-9A-Za-z]{16,}"  # Stripe
            r"|AIza[0-9A-Za-z_-]{35}"  # Google
            r"|hf_[A-Za-z0-9]{30,}"  # Hugging Face
            r"|npm_[A-Za-z0-9]{36}"
            r"|pypi-[A-Za-z0-9_-]{50,}"
            r")"
        ),
        0,
    ),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
        0,
    ),
    (
        "bearer-token",
        re.compile(r"\b[Bb]earer\s+([A-Za-z0-9._~+/=-]{20,})"),
        1,
    ),
    # scheme://user:password@host — only the password is blanked out.
    (
        "url-password",
        re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:(?!\[REDACTED:)([^\s/@]{3,})@"),
        1,
    ),
]

# A value the text itself labels as a secret: password=..., api_key: "...".
_LABELLED = re.compile(
    r"""\b(?:password|passwd|secret|token
           |api[_-]?key|access[_-]?key|access[_-]?token|auth[_-]?token
           |client[_-]?secret|private[_-]?key)
        \s*[=:]\s*["']?
        ([^\s"',;]{8,})""",
    re.IGNORECASE | re.VERBOSE,
)


def _looks_like_a_secret(value: str) -> bool:
    """A labelled value counts when it mixes letters and digits and is not code.

    ``password: required``, ``token = os.environ["X"]`` and
    ``secret: /run/secrets/db1`` are not secrets; ``password=Tr0ub4dor`` is.
    """
    if any(ch in value for ch in "([{$<"):
        return False
    if value.startswith(("/", "~", "./", "../")) or value[1:3] == ":\\":
        return False  # a path
    return any(c.isdigit() for c in value) and any(c.isalpha() for c in value)


def redact(text: str) -> tuple[str, list[str]]:
    """Blank out credentials in *text*.

    Returns the text with each credential replaced by ``[REDACTED:<kind>]``
    and the kinds that were found, in the order they were first seen.  Text
    without credentials comes back unchanged with an empty list.
    """
    found: list[str] = []

    def blank(kind: str, group: int) -> Callable[[re.Match[str]], str]:
        def replace(match: re.Match[str]) -> str:
            if kind not in found:
                found.append(kind)
            start, end = match.span(group)
            whole_start, whole_end = match.span(0)
            return (
                match.string[whole_start:start]
                + f"[REDACTED:{kind}]"
                + match.string[end:whole_end]
            )

        return replace

    for kind, pattern, group in _PATTERNS:
        text = pattern.sub(blank(kind, group), text)

    def labelled(match: re.Match[str]) -> str:
        if not _looks_like_a_secret(match.group(1)):
            return match.group(0)
        return blank("labelled-secret", 1)(match)

    text = _LABELLED.sub(labelled, text)
    return text, found
