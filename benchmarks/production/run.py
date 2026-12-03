"""Run the production-shaped scenario through the real store/recall path.

Everything goes through a ``MemoryEngine`` on a throwaway data directory —
the same methods the MCP tools call — so gating, chunking, namespaces,
dating, Hebbian reinforcement and pin injection are all exercised.

Usage:
    uv run python -m benchmarks.production.run
"""

from __future__ import annotations

import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from myelin.config import MyelinSettings
from myelin.engine import MemoryEngine

from .scenario import FORGOTTEN, MEMORIES, QUERIES, UPDATES

_TOP_K = 5


def _store(
    engine: MemoryEngine, item: dict[str, Any], content: str, **extra: Any
) -> dict[str, Any]:
    return engine.store(
        content,
        project=item.get("project", ""),
        scope=item.get("scope", ""),
        agent_id=item.get("agent", ""),
        **extra,
    )


def _stored_on(item: dict[str, Any]) -> datetime | None:
    """The day a scenario memory should appear to have been stored."""
    now = datetime.now().astimezone()  # memories are dated by local day
    if "days_ago" in item:
        return now - timedelta(days=item["days_ago"])
    if item.get("when") == "last_week":  # Thursday of the previous week
        return now - timedelta(days=now.weekday() + 4)
    if item.get("when") == "last_month":  # the 15th of the previous month
        return (now.replace(day=1) - timedelta(days=1)).replace(day=15)
    return None


def _backdate(engine: MemoryEngine, memory_id: str, then: datetime) -> None:
    """Make a memory look as if it had been stored at *then*.

    The one step that cannot go through the public path: the store always
    stamps "now".
    """
    engine.hippocampus._collection.update(
        ids=[memory_id],
        metadatas=[{"created_at": then.isoformat(), "session_date": then.toordinal()}],
    )


def _load(engine: MemoryEngine) -> dict[str, str]:
    """Store the scenario; return stored-memory id (parent id) -> scenario key."""
    hc = engine.hippocampus
    key_of: dict[str, str] = {}

    def remember(key: str, stored: dict[str, Any]) -> None:
        if stored["id"] is None:
            raise RuntimeError(f"scenario memory {key!r} was rejected: {stored}")
        parent = hc.get_by_ids([stored["id"]])[0].metadata.parent_id
        key_of[parent or stored["id"]] = key

    for item in MEMORIES:
        stored = _store(engine, item, item["content"])
        remember(item["key"], stored)
        then = _stored_on(item)
        if then is not None:
            _backdate(engine, stored["id"], then)
        if item.get("pin"):
            engine.pin(stored["id"])

    for item in UPDATES:
        remember(item["replaces"], _store(engine, item, item["old"]))
        remember(item["key"], _store(engine, item, item["new"], overwrite=True))

    for item in FORGOTTEN:
        stored = _store(engine, item, item["content"])
        remember(item["key"], stored)
        engine.forget(stored["id"])

    return key_of


def run() -> list[dict[str, Any]]:
    """Run every query; one result dict per query."""
    data_dir = Path(tempfile.mkdtemp(prefix="myelin-production-eval-"))
    engine = MemoryEngine(MyelinSettings(data_dir=data_dir, consolidation_interval=0))
    key_of = _load(engine)

    results: list[dict[str, Any]] = []
    for q in QUERIES:
        recalled = engine.recall(
            q["query"],
            n_results=_TOP_K,
            project=q.get("project", ""),
            scope=q.get("scope", ""),
            agent_id=q.get("agent", ""),
        )
        if q["category"] != "pinned":
            # A pin is injected ahead of every recall; rank what was found.
            recalled = [r for r in recalled if not r["pinned"]]
        keys = [key_of.get(r["parent_id"] or r["id"], "?") for r in recalled]
        expect, forbid = q.get("expect", []), q.get("forbid", [])
        leaked = [k for k in keys[:_TOP_K] if k in forbid]
        need = q.get("min_hits", 1) if expect else 0
        found = len({k for k in keys[:_TOP_K] if k in expect})
        ok_at_5 = found >= need and not leaked
        # R@1: the first result is an expected memory (for multi-hit and
        # forbid-only queries there is no single right answer: same as R@5).
        single = expect and need == 1
        ok_at_1 = ok_at_5 and (keys[:1] != [] and keys[0] in expect if single else True)
        results.append(
            {
                "id": q["id"],
                "category": q["category"],
                "query": q["query"],
                "returned": keys[:_TOP_K],
                "leaked": leaked,
                "R@1": bool(ok_at_1),
                "R@5": bool(ok_at_5),
            }
        )
    engine.close()
    return results


def score(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate to the shape the regression gate compares."""

    def rates(rows: list[dict[str, Any]]) -> dict[str, float]:
        return {
            m: round(sum(r[m] for r in rows) / len(rows), 4) for m in ("R@1", "R@5")
        }

    categories = sorted({r["category"] for r in results})
    return {
        "n": len(results),
        "overall": rates(results),
        "by_category": {
            c: rates([r for r in results if r["category"] == c]) for c in categories
        },
    }


def main() -> None:
    results = run()
    scores = score(results)
    print(f"\nProduction scenario (n={scores['n']}): {scores['overall']}")
    for category, metrics in scores["by_category"].items():
        print(f"  {category}: {metrics}")
    for r in results:
        if not r["R@5"] or not r["R@1"]:
            mark = "MISS" if not r["R@5"] else "not first"
            print(f"  [{mark}] {r['id']}: {r['query']!r} -> {r['returned']}")


if __name__ == "__main__":
    main()
