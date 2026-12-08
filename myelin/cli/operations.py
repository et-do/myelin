"""The commands that run one operation of the engine and print its report."""

from __future__ import annotations

import argparse
import json
import sys

from ..backup import BackupError
from ..engine import MemoryEngine
from .command import JSON, Commands, arg

commands = Commands()


@commands.add("status", help="Show memory system status")
def cmd_status(_args: argparse.Namespace, engine: MemoryEngine) -> None:
    print(json.dumps(engine.status(), indent=2))


@commands.add("decay", help="Prune stale memories")
def cmd_decay(_args: argparse.Namespace, engine: MemoryEngine) -> None:
    pruned = engine.decay_sweep()["pruned"]
    if pruned:
        print(f"Pruned {pruned} stale memories.")
    else:
        print("No stale memories found.")


@commands.add("serve", help="Run MCP server")
def cmd_serve(_args: argparse.Namespace, _engine: MemoryEngine) -> None:
    from ..mcp import main as serve_main

    serve_main()


@commands.add("consolidate", help="Replay memories into semantic network")
def cmd_consolidate(_args: argparse.Namespace, engine: MemoryEngine) -> None:
    print(json.dumps(engine.consolidate(), indent=2))


@commands.add(
    "scan",
    arg(
        "--redact",
        action="store_true",
        help="Blank the credentials out in place instead of only listing them",
    ),
    JSON,
    help="Find credentials (tokens, keys, passwords) in stored memories",
)
def cmd_scan(args: argparse.Namespace, engine: MemoryEngine) -> None:
    """List stored memories that contain credentials; --redact blanks them out.

    Exits with status 1 when credentials are found and left in place, so the
    command can guard a commit or an export of the data directory.
    """
    report = engine.scan_credentials(fix=args.redact)
    found = report["found"]
    if args.json:
        print(json.dumps(report, indent=2))
    elif not found:
        print(f"Scanned {report['scanned']} memories. No credentials found.")
    else:
        print(
            f"Scanned {report['scanned']} memories. "
            f"Credentials found in {len(found)} place(s):\n"
        )
        for f in found:
            project = f["project"] or "-"
            print(f"  {f['id']}  {f['where']:<8} {project:<16} {', '.join(f['kinds'])}")
        print()
        if report["fixed"]:
            print("Blanked out in place. The memories keep their ids, dates and pins.")
            print(
                "Rotate these credentials all the same: they were on disk in plain "
                "text, and deleted text can remain inside the database files."
            )
        else:
            print("Run `myelin scan --redact` to blank them out.")
            print("Whatever is listed here is on disk in plain text: rotate it.")
    if found and not report["fixed"]:
        sys.exit(1)


def _human_size(n: float) -> str:
    for unit in ("bytes", "KB", "MB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


@commands.add(
    "backup",
    arg("dest", help="Folder to create; must not exist or be empty"),
    help="Copy the data directory to a new folder, clients running or not",
)
def cmd_backup(args: argparse.Namespace, engine: MemoryEngine) -> None:
    """Copy the data directory to a new folder; clients may keep running."""
    try:
        report = engine.backup(args.dest)
    except BackupError as exc:
        print(f"No backup was made: {exc}.", file=sys.stderr)
        sys.exit(1)
    print(
        f"Backed up {report['files']} files ({_human_size(report['bytes'])}) "
        f"to {report['destination']} in {report['seconds']} s."
    )
    print(
        "To restore: stop every client, then put this folder in place of "
        f"{engine.cfg.data_dir}."
    )


@commands.add(
    "reindex",
    help="Embed every memory again and rebuild the vector index "
    "(repairs a damaged index, applies a new embedding model)",
)
def cmd_reindex(_args: argparse.Namespace, engine: MemoryEngine) -> None:
    """Embed every memory again and build the vector index anew."""

    def show(done: int, total: int) -> None:
        print(f"\r{done} of {total} embedded", end="", file=sys.stderr, flush=True)

    watching = sys.stderr.isatty()
    report = engine.reindex(show if watching else None)
    if watching:
        print(file=sys.stderr)
    print(
        f"Rebuilt the vector index of {engine.cfg.data_dir}: "
        f"{report['memories']} memories and {report['summaries']} summaries "
        f"embedded with {report['embedding_model']} in {report['seconds']} s."
    )


@commands.add(
    "graph",
    arg(
        "--port",
        type=int,
        default=0,
        help="Port to serve on (default: random free port)",
    ),
    arg(
        "--min-weight",
        dest="min_weight",
        type=float,
        default=0.0,
        help="Minimum edge weight to include (default: 0 = all)",
    ),
    arg(
        "--limit",
        type=int,
        default=300,
        help="Max nodes to display, ordered by degree (default: 300)",
    ),
    arg(
        "--no-open",
        dest="no_open",
        action="store_true",
        help="Do not open browser automatically",
    ),
    help="Serve interactive entity graph in the browser",
)
def cmd_graph(args: argparse.Namespace, engine: MemoryEngine) -> None:
    """Serve the interactive admin dashboard."""
    from ..ui.serve import serve_graph

    serve_graph(args, engine)
