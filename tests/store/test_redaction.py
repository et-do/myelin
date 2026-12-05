"""Tests for credential detection (myelin.store.redaction).

The sample credentials are assembled at run time so that no file in the
repository contains a string that looks like a live token.
"""

from __future__ import annotations

import pytest

from myelin.store.redaction import redact

_PEM = (
    "-----BEGIN RSA " + "PRIVATE KEY-----\n"
    "MIIEpAIBAAKCAQEA7x1\nq9Zb3kT2\n"
    "-----END RSA " + "PRIVATE KEY-----"
)

CREDENTIALS = [
    (
        "github-token",
        "The bot pushes with ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8",
    ),
    ("github-token", "token github_pat_" + "11ABCDEFG0abcdefghijkl_mnopqrstuvwxyzAB"),
    ("gitlab-token", "CI uses glpat-" + "x1Y2z3A4b5C6d7E8f9G0"),
    ("aws-access-key", "uploader key AKIA" + "IOSFODNN7EXAMPLE"),
    ("slack-token", "bot token xoxb-" + "123456789012-abcdefghijklmnop"),
    ("api-key", "OPENAI_API_KEY=sk-" + "proj-abcdefghijklmnopqrstuvwxyz012345"),
    ("api-key", "payments use sk_" + "live_" + "4eC39HqLyjWDarjtT1zdp7dc"),
    ("api-key", "HF_TOKEN=hf_" + "abcdefghijklmnopqrstuvwxyzABCDEFGH"),
    (
        "jwt",
        "cookie was eyJ"
        + "hbGciOiJIUzI1NiJ9"
        + ".eyJ"
        + "zdWIiOiIxMjM0NTY3ODkwIn0"
        + ".dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
    ),
    ("private-key", "the deploy key is\n" + _PEM + "\nrotate it yearly"),
    (
        "bearer-token",
        "curl -H 'Authorization: Bearer " + "abcdefghijklmnopqrstuvwxyz0123456789'",
    ),
    (
        "url-password",
        "staging DB: postgres://app:" + "Sup3rS3cret" + "@db.internal/app",
    ),
    ("labelled-secret", 'config: password = "' + "Tr0ub4dor&3" + '"'),
    ("labelled-secret", "api_key: " + "9f8e7d6c5b4a3210"),
]

HARMLESS = [
    "We sign JWTs with RS256 so the gateway can verify without the signing secret",
    "The password is stored in Vault and rotated every ninety days",
    "password: required, min 12 characters",
    "token = os.environ['GITHUB_TOKEN']",
    "api_key: ${OPENAI_API_KEY}",
    "Set api_key=<your-key> in the config",
    "commit 7ba5e81531927695b0fe49b08a513f8b0aa2e467 fixed it",
    "request id 123e4567-e89b-12d3-a456-426614174000 failed",
    "Docs live at https://docs.example.com/guide and git@github.com:org/repo.git",
    "The rate limit is 100 requests per minute per token: enforced at the gateway",
    "sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    "Use AKIA-style keys only in the sandbox account",
    "secret: none of the services share one",
    "The access token: expires after 15 minutes",
    "max_tokens: 4096 and temperature: 0.2",
    "pwd: /home/vscode/project1 was the working directory",
    "secret: /run/secrets/db1 is mounted read-only",
]


@pytest.mark.parametrize(("kind", "text"), CREDENTIALS)
def test_credential_is_blanked_out_and_named(kind: str, text: str) -> None:
    clean, kinds = redact(text)
    assert kinds == [kind]
    assert f"[REDACTED:{kind}]" in clean
    assert clean != text


@pytest.mark.parametrize("text", HARMLESS)
def test_text_about_secrets_is_left_alone(text: str) -> None:
    assert redact(text) == (text, [])


def test_only_the_credential_is_removed() -> None:
    token = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    clean, _ = redact(f"The bot pushes tags with {token} every night")
    assert clean == "The bot pushes tags with [REDACTED:github-token] every night"


def test_url_keeps_everything_but_the_password() -> None:
    clean, _ = redact("postgres://app:" + "Sup3rS3cret" + "@db.internal:5432/app")
    assert clean == "postgres://app:[REDACTED:url-password]@db.internal:5432/app"


def test_private_key_without_its_end_marker_is_still_removed() -> None:
    cut_off = (
        "-----BEGIN OPENSSH " + "PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAA\nQyNTUxOQ"
    )
    clean, kinds = redact("key:\n" + cut_off)
    assert kinds == ["private-key"]
    assert "b3BlbnNzaC1rZXk" not in clean


def test_several_kinds_are_listed_once_each_in_order_found() -> None:
    text = (
        "AKIA" + "IOSFODNN7EXAMPLE" + " and AKIA" + "ABCDEFGHIJKLMNOP"
        " then postgres://u:" + "p4ssw0rd" + "@h/db"
    )
    assert redact(text)[1] == ["aws-access-key", "url-password"]


@pytest.mark.parametrize(("kind", "text"), CREDENTIALS)
def test_redacted_text_scans_clean(kind: str, text: str) -> None:
    """A placeholder must never be taken for a credential itself.

    Otherwise `myelin scan` keeps reporting a memory it has already cleaned.
    """
    once, _ = redact(text)
    assert redact(once) == (once, [])
