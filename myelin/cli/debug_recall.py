"""``myelin debug-recall``: a recall with every ranking step written out."""

from __future__ import annotations

import argparse
import json
from typing import Any

from ..engine import MemoryEngine
from .command import JSON, Commands, arg

commands = Commands()

# What each recorded ranking stage means, for `debug-recall`.
_STAGE_LABELS = {
    "similarity": "embedding similarity",
    "gist_injection": "found through its session summary",
    "topic_overlap": "shares topic keywords with the query",
    "speaker": "speaker named in the query",
    "gist": "session summary matches",
    "recency": "recent",
    "reranker": "cross-encoder blend",
    "time_window": "dated in the period asked for",
    "probe_query": "kept from: the query as asked",
    "probe_keywords": "kept from: the query's keywords",
    "probe_expanded": "kept from: the query plus related entities",
    "merged_reranker": "cross-encoder blend, merged candidates",
    "shared_evidence": "several chunks of this memory matched",
    "related_entities": "mentions entities related to the query",
    "co_access": "recalled together with other results before",
}


@commands.add(
    "debug-recall",
    arg("query", help="Query string to recall against"),
    arg("-n", type=int, default=5, metavar="N", help="Number of results (default: 5)"),
    arg("--project", default="", help="Filter by project"),
    arg("--language", default="", help="Filter by language"),
    arg("--scope", default="", help="Filter by scope"),
    arg("--memory-type", dest="memory_type", default="", help="Filter by memory_type"),
    arg("--agent-id", dest="agent_id", default="", help="Filter by agent namespace"),
    JSON,
    help="Run a recall query and show full pipeline breakdown",
)
def cmd_debug_recall(args: argparse.Namespace, engine: MemoryEngine) -> None:
    data = engine.debug_recall(
        query=args.query,
        n_results=args.n,
        project=args.project or "",
        language=args.language or "",
        scope=args.scope or "",
        memory_type=args.memory_type or "",
        agent_id=args.agent_id or "",
    )

    if args.json:
        print(json.dumps(data, indent=2, default=str))
        return

    print()
    _sep("═")
    print("  MYELIN DEBUG RECALL")
    _sep("═")
    print(f'  Query          "{data["query"]}"')
    print(f"  Memory count   {data['memory_count']}")
    print()
    _print_query_plan(data)
    _print_gate_check(data["gate_check"])

    results = data["results"]
    if not results:
        print("  No results found.")
        print()
        _sep("═")
        return

    print(f"  RESULTS  (top {len(results)})")
    for r in results:
        _print_result(r)
    print()
    _sep("═")
    print()


_WIDTH = 72  # of the report, in characters


def _sep(char: str = "─") -> None:
    print(char * _WIDTH)


def _kv(label: str, value: object, width: int = 18) -> None:
    print(f"  {label:<{width}}{value}")


def _print_query_plan(data: dict[str, Any]) -> None:
    """What was inferred from the query, and the filters the recall ran with."""
    print("  QUERY PLAN  (PFC inference)")
    _sep()
    qp = data["query_plan"]
    _kv("memory_type →", qp["memory_type"] or "none inferred")
    _kv("scope_hint  →", qp["scope_hint"] or "none inferred")
    if qp["signals"]:
        signals_str = "  ".join(f"{k}={v}" for k, v in qp["signals"].items())
        _kv("signals", signals_str)
    fa = data["filters_applied"]
    explicit = {k: v for k, v in fa.items() if v and not k.startswith("auto_")}
    auto = {k[5:]: v for k, v in fa.items() if k.startswith("auto_") and v}
    if explicit:
        _kv("explicit →", "  ".join(f"{k}={v}" for k, v in explicit.items()))
    if auto:
        _kv("auto-applied →", "  ".join(f"{k}={v}" for k, v in auto.items()))
    elif not explicit:
        _kv("filters →", "none")
    print()


def _print_gate_check(gc: dict[str, Any]) -> None:
    gate_label = "✓ ok" if gc["would_store"] else f"✗ {gc['reason']}"
    print("  AMYGDALA GATE  (would this query be stored as a memory?)")
    _sep()
    _kv("verdict →", gate_label)
    print()


def _print_result(r: dict[str, Any]) -> None:
    """One result: its scores, where it is filed, its text and each ranking step."""
    _sep()
    rank = r["rank"]
    score = r["final_score"]
    bi = r["bi_encoder_sim"]
    ce = r["ce_score"]
    hebb = r["hebbian_weight"]
    mt = r.get("memory_type") or "—"
    sc = r.get("scope") or "—"
    proj = r.get("project") or "—"
    acc = r.get("access_count", 0)

    bi_str = f"{bi:.4f}" if bi is not None else "n/a"
    ce_str = f"{ce:.4f}" if ce is not None else "n/a (CE disabled)"

    print(f"  #{rank}  score={score:.4f}  bi={bi_str}  ce={ce_str}  hebbian={hebb:.3f}")
    print(f"  {r['id']}  [{proj} / {sc} / {mt}]  access={acc}")
    # Wrap content preview at _WIDTH-4 chars
    preview = r["content_preview"]
    chunk = _WIDTH - 4
    lines = [preview[i : i + chunk] for i in range(0, len(preview), chunk)]
    for line in lines:
        print(f"    {line}")
    # Each stage that touched this result, and the score it left.
    for step in r["steps"]:
        label = _STAGE_LABELS.get(step["stage"], step["stage"])
        signal = f"  [{step['signal']:.4f}]" if step["signal"] is not None else ""
        print(f"      {step['score']:>8.4f}  {label}{signal}")
