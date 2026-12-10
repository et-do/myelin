"""Tests for the counts behind ``myelin stats``."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from myelin.stats import breakdown

NOW = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)


def counts(
    *metadata: dict[str, Any], max_idle_days: int = 60, min_access_count: int = 2
):  # type: ignore[no-untyped-def]
    return breakdown(
        list(metadata),
        now=NOW,
        max_idle_days=max_idle_days,
        min_access_count=min_access_count,
    )


def aged(days: float, **fields: Any) -> dict[str, Any]:
    then = (NOW - timedelta(days=days)).isoformat()
    return {"created_at": then, "last_accessed": then, **fields}


def test_nothing_stored() -> None:
    assert counts() == {
        "by_type": {},
        "by_project": {},
        "by_scope": {},
        "by_region": {},
        "access": {"hot": 0, "lukewarm": 0, "cold": 0},
        "age": {"<7d": 0, "7-30d": 0, "30-90d": 0, "90-365d": 0, ">1yr": 0},
        "decay_candidates": 0,
    }


def test_each_age_falls_into_its_bucket() -> None:
    result = counts(
        *(aged(days) for days in (0, 6.9, 7, 29, 30, 89, 90, 364, 365, 900))
    )
    assert result["age"] == {
        "<7d": 2,
        "7-30d": 2,
        "30-90d": 2,
        "90-365d": 2,
        ">1yr": 2,
    }


def test_access_counts_are_cold_warm_or_hot() -> None:
    result = counts(*(aged(1, access_count=n) for n in (0, 0, 1, 2, 40)), aged(1))
    assert result["access"] == {"hot": 2, "lukewarm": 1, "cold": 3}


def test_a_decay_candidate_is_idle_and_rarely_recalled() -> None:
    result = counts(
        aged(61, access_count=0),  # idle and never recalled
        aged(61, access_count=1),  # idle and recalled once
        aged(61, access_count=2),  # idle, but recalled often enough
        aged(59, access_count=0),  # never recalled, but not idle yet
    )
    assert result["decay_candidates"] == 2


def test_a_date_that_cannot_be_read_counts_as_today() -> None:
    result = counts(
        {"created_at": "not a date", "last_accessed": "not a date"},
        {},  # no dates at all
        {"created_at": "2020-01-01T00:00:00", "last_accessed": "2020-01-01T00:00:00"},
    )
    assert result["age"]["<7d"] == 2
    assert result["age"][">1yr"] == 1  # a time without a zone is read as UTC
    assert result["decay_candidates"] == 1


def test_fields_left_empty_are_counted_under_a_name_of_their_own() -> None:
    result = counts(
        aged(1, memory_type="semantic", project="ops", scope="release"),
        aged(1, memory_type="semantic", project="ops", ec_region="security"),
        aged(1),
    )
    assert result["by_type"] == {"semantic": 2, "unknown": 1}
    assert result["by_project"] == {"ops": 2, "(none)": 1}
    assert result["by_scope"] == {"(none)": 2, "release": 1}
    assert result["by_region"] == {"(none)": 2, "security": 1}


def test_only_the_ten_largest_projects_and_scopes_are_listed() -> None:
    result = counts(*(aged(1, project=f"p{n}", scope=f"s{n}") for n in range(15)))
    assert len(result["by_project"]) == 10
    assert len(result["by_scope"]) == 10
