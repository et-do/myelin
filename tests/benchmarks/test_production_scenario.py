"""The production scenario must be internally consistent (no models needed)."""

from __future__ import annotations

from benchmarks.production.scenario import FORGOTTEN, MEMORIES, QUERIES, UPDATES


def test_queries_only_reference_memories_that_exist() -> None:
    keys = [m["key"] for m in MEMORIES + FORGOTTEN]
    keys += [u["key"] for u in UPDATES] + [u["replaces"] for u in UPDATES]
    assert len(keys) == len(set(keys)), "duplicate memory key"

    ids = [q["id"] for q in QUERIES]
    assert len(ids) == len(set(ids)), "duplicate query id"
    for q in QUERIES:
        referenced = set(q.get("expect", [])) | set(q.get("forbid", []))
        assert referenced, f"{q['id']} checks nothing"
        assert referenced <= set(keys), f"{q['id']}: {referenced - set(keys)}"
        assert q.get("min_hits", 1) <= max(len(q.get("expect", [])), 1)


def test_scenario_memories_contain_nothing_the_store_would_redact() -> None:
    """The scenario measures ranking; a redaction would change what it stores."""
    from benchmarks.production.scenario import FORGOTTEN, MEMORIES, UPDATES
    from myelin.store.redaction import redact

    texts = [m["content"] for m in MEMORIES + FORGOTTEN]
    texts += [text for u in UPDATES for text in (u["old"], u["new"])]
    assert [t for t in texts if redact(t)[1]] == []
