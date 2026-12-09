"""Tests for reading the header of a Markdown note."""

from __future__ import annotations

from myelin.integrations import frontmatter


def test_fields_and_body() -> None:
    fields, body = frontmatter.read("---\nproject: api\nScope: auth\n---\n\nThe text\n")
    assert fields == {"project": "api", "scope": "auth"}
    assert body == "\nThe text\n"


def test_a_note_without_a_header_is_all_body() -> None:
    assert frontmatter.read("Just a note\n---\nwith a rule") == (
        {},
        "Just a note\n---\nwith a rule",
    )


def test_quotes_around_a_value_are_not_part_of_it() -> None:
    fields, _ = frontmatter.read(
        "---\ntitle: \"Deploys: when\"\ncreated_at: '2026-12-01T10:00:00'\n---\n"
    )
    assert fields == {"title": "Deploys: when", "created_at": "2026-12-01T10:00:00"}


def test_a_key_with_nothing_after_the_colon_is_empty() -> None:
    """It used to take the next line as its value."""
    fields, _ = frontmatter.read("---\nproject:\nscope: auth\n---\ntext")
    assert fields == {"project": "", "scope": "auth"}


def test_a_list_of_items_comes_back_joined_with_commas() -> None:
    fields, _ = frontmatter.read(
        "---\ntags:\n  - myelin\n  - type/semantic\n- 'bug'\nproject: api\n---\ntext"
    )
    assert fields == {"tags": "myelin,type/semantic,bug", "project": "api"}


def test_a_list_on_the_line() -> None:
    fields, _ = frontmatter.read('---\ntags: [bug, "login", ]\nother: a, b\n---\n')
    assert fields == {"tags": "bug,login", "other": "a, b"}


def test_windows_line_ends() -> None:
    fields, body = frontmatter.read("---\r\nproject: api\r\n---\r\nline one\r\ntwo")
    assert fields == {"project": "api"}
    assert body == "line one\ntwo"


def test_an_indented_line_is_not_a_field() -> None:
    fields, _ = frontmatter.read("---\nmeta:\n  nested: value\nproject: api\n---\n")
    assert fields == {"meta": "", "project": "api"}
