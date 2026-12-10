"""``myelin stats``: what is stored, drawn as bars in the terminal."""

from __future__ import annotations

import argparse
import json
from typing import Any

from ..engine import MemoryEngine
from .command import JSON, Commands, arg

commands = Commands()

# ANSI colour helpers — no external dependencies
_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_CYAN = "\033[36m"
_MAGENTA = "\033[35m"
_RED = "\033[31m"
_BLUE = "\033[34m"
_WHITE = "\033[97m"

_BAR_CHARS = "█▓▒░"
_BAR_WIDTH = 20


def _bar(value: int, total: int, width: int = _BAR_WIDTH) -> str:
    """Return a filled progress bar string."""
    if total == 0:
        return "░" * width
    filled = round(width * value / total)
    empty = width - filled
    return _GREEN + "█" * filled + _DIM + "░" * empty + _RESET


def _pct(value: int, total: int) -> str:
    if total == 0:
        return "  0.0%"
    return f"{100 * value / total:5.1f}%"


def _header(title: str, width: int = 60) -> None:
    print()
    print(_BOLD + _CYAN + "  " + title + _RESET)
    print(_DIM + "  " + "─" * (width - 2) + _RESET)


def _row(label: str, value: int, total: int, label_width: int = 18) -> None:
    bar = _bar(value, total)
    pct = _pct(value, total)
    print(
        f"  {_WHITE}{label:<{label_width}}{_RESET} "
        f"{bar} {_YELLOW}{value:>6}{_RESET}  {_DIM}{pct}{_RESET}"
    )


@commands.add(
    "stats",
    arg("--project", default="", help="Filter to a specific project"),
    arg("--agent-id", dest="agent_id", default="", help="Filter to an agent namespace"),
    JSON,
    help="Show memory KPI dashboard",
)
def cmd_stats(args: argparse.Namespace, engine: MemoryEngine) -> None:
    d = engine.stats(project=args.project or "", agent_id=args.agent_id or "")

    if args.json:
        print(json.dumps(d, indent=2))
        return

    print()
    _rule()
    title = "  MYELIN MEMORY STATS"
    if d["filter"]["project"]:
        title += f"  {_DIM}[project={d['filter']['project']}]{_RESET}"
    if d["filter"]["agent_id"]:
        title += f"  {_DIM}[agent={d['filter']['agent_id']}]{_RESET}"
    print(_BOLD + _CYAN + title + _RESET)
    _rule()
    _print_summary(d)

    if d["total"] == 0:
        print()
        print(f"  {_DIM}No memories found.{_RESET}")
        print()
        _rule()
        return

    _print_breakdowns(d, one_project=bool(args.project))
    _print_decay(d["decay_candidates"])
    print()
    _rule()
    print()


def _rule() -> None:
    print(_DIM + "═" * 60 + _RESET)


def _print_summary(d: dict[str, Any]) -> None:
    """How much there is of everything, one number per line."""
    hebb = d["hebbian"]
    print()
    cols = [
        ("Memories", str(d["total"]), _GREEN),
        ("Entities", str(d["entity_count"]), _CYAN),
        ("Relationships", str(d["relationship_count"]), _CYAN),
        ("Pinned", str(d["pinned_count"]), _YELLOW),
        ("Hebbian links", str(hebb["link_count"]), _MAGENTA),
    ]
    for label, val, colour in cols:
        print(f"  {_DIM}{label:<18}{_RESET}{colour}{_BOLD}{val}{_RESET}")

    if hebb["link_count"] > 0:
        print(
            f"  {_DIM}{'Avg link weight':<18}{_RESET}"
            f"{_DIM}{hebb['avg_weight']:.4f}  max {hebb['max_weight']:.4f}{_RESET}"
        )


def _section(title: str, counts: dict[str, int], total: int) -> None:
    """A heading and one bar per entry of *counts*."""
    _header(title, 60)
    for label, count in counts.items():
        _row(label, count, total)


def _print_breakdowns(d: dict[str, Any], *, one_project: bool) -> None:
    """The memories by type, project, scope, domain, access and age."""
    total = d["total"]
    _section("Memory Type", d["by_type"], total)
    if not one_project and len(d["by_project"]) > 1:
        _section("Top Projects", d["by_project"], total)
    if len(d["by_scope"]) > 1:
        _section("Top Scopes", d["by_scope"], total)
    # By region (entorhinal context), when any memory has one
    if any(region != "(none)" for region in d["by_region"]):
        _section("Knowledge Domains", d["by_region"], total)
    acc = d["access"]
    _section(
        "Access Health",
        {
            "hot  (≥2 recalls)": acc["hot"],
            "warm (1 recall)": acc["lukewarm"],
            "cold (never)": acc["cold"],
        },
        total,
    )
    _section("Memory Age", d["age"], total)


def _print_decay(cands: int) -> None:
    print()
    if cands == 0:
        dc_str = _GREEN + "0 decay candidates" + _RESET
    else:
        dc_str = (
            _RED
            + _BOLD
            + str(cands)
            + _RESET
            + f" decay candidates  {_DIM}(run `myelin decay` to prune){_RESET}"
        )
    print(f"  {dc_str}")
