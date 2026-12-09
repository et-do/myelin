"""MCP server: exposes one :class:`~myelin.engine.MemoryEngine` as MCP tools.

Everything a tool does happens in the engine.  This module adds what belongs
to the server process: the MCP handshake, request logging, JSON encoding,
model warm-up and the periodic decay timer.
"""

from __future__ import annotations

import atexit
import json
import logging
import signal
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from typing import Any
from uuid import uuid4

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import __version__
from .config import MyelinSettings
from .engine import MemoryEngine
from .errors import DamagedIndexError
from .log import request_id, setup_logging, suppress_noisy_loggers

logger = logging.getLogger(__name__)

# The engine every tool call goes through.  Creating it opens nothing, so the
# server can answer the MCP handshake before any store or model is loaded.
_engine = MemoryEngine()


def configure(cfg: MyelinSettings) -> None:
    """Point the server at another configuration (used by tests)."""
    global _engine
    _engine.close()
    _engine = MemoryEngine(cfg)


@asynccontextmanager
async def _lifespan(_: MCPServer) -> AsyncIterator[None]:
    """Start the background start-up work and the decay timer; clean up on shutdown.

    Start-up work runs on its own thread and is not awaited: a client that
    waits tens of seconds for ``initialize`` gives up.  A tool call that
    arrives first simply waits for the models itself.
    """
    engine = _engine
    threading.Thread(
        target=_start_up_in_background, name="myelin-start-up", daemon=True
    ).start()
    engine.decay_timer.start()
    yield
    engine.decay_timer.stop()


mcp = MCPServer("myelin", version=__version__, lifespan=_lifespan)


def _start_up_in_background() -> None:
    """Thread target for the lifespan: load the models, then refresh the graph.

    Neither failure may kill the server.

    The entity graph is rebuilt here because the every-N-stores trigger
    counts stores since the process started: a server that is restarted
    before it reaches N never consolidated, and its graph stayed as old as
    the last time someone ran ``consolidate`` by hand.
    """
    engine = _engine
    try:
        engine.warm_up()
    except Exception:
        logger.exception("model warm-up failed; will retry on the first tool call")
    if engine.cfg.consolidation_interval > 0:
        try:
            engine.consolidate()
        except Exception:
            logger.exception("start-up consolidation failed; the graph is unchanged")


def shutdown() -> None:
    """Close the engine's stores (registered with ``atexit``)."""
    logger.info("shutting down")
    _engine.close()


def _signal_handler(_signum: int, _frame: Any) -> None:
    raise SystemExit(0)


@contextmanager
def _track(operation: str) -> Iterator[None]:
    """Set a request ID and log operation duration."""
    rid = uuid4().hex[:12]
    token = request_id.set(rid)
    t0 = time.monotonic()
    logger.info("%s started", operation)
    try:
        yield
        dt = (time.monotonic() - t0) * 1000
        logger.info("%s completed in %.1fms", operation, dt)
    except DamagedIndexError as exc:
        # The SDK tells the client what a ToolError says and nothing of any
        # other exception.  This one says what the user has to do.
        logger.warning("%s refused: %s", operation, exc)
        raise ToolError(str(exc)) from exc
    except Exception:
        dt = (time.monotonic() - t0) * 1000
        logger.exception("%s failed after %.1fms", operation, dt)
        raise
    finally:
        request_id.reset(token)


# ------------------------------------------------------------------
# Tools
# ------------------------------------------------------------------
#
# Every tool returns one JSON document as text.  ``structured_output=False``
# keeps the MCP SDK from also sending that text wrapped as
# ``{"result": "<the text>"}``: clients that show or read that field got
# JSON inside a JSON string, every quote escaped.


@mcp.tool(structured_output=False)
def store(
    content: str,
    project: str = "",
    language: str = "",
    scope: str = "",
    memory_type: str = "",
    tags: str = "",
    source: str = "",
    overwrite: bool = False,
    agent_id: str = "",
    relations: str = "",
) -> str:
    """Store a memory with optional context metadata.

    Args:
        content: The information to remember.
        project: Cortical region — project name for scoped retrieval.
        language: Programming language context.
        scope: Engram cluster — domain scope (e.g. "auth", "database").
        memory_type: Memory system (episodic/semantic/procedural/prospective).
        tags: Comma-separated tags for categorization.
        source: Which tool stored this ("copilot", "cursor", etc.).
        overwrite: If True and content is a near-duplicate of an existing
            memory, replace the old memory instead of rejecting.  The
            response will include ``"replaced": <old_parent_id>`` and
            ``"status": "updated"``.
        agent_id: Namespace of the storing agent or bot.  Memories stored
            with an agent_id are private to that agent; without one they
            are shared with every agent.  Defaults to the server's
            MYELIN_AGENT_ID setting.
        relations: JSON-encoded list of [subject, predicate, object] triples
            to assert as relationship edges immediately, e.g.
            ``'[["AuthService","depends_on","JWTHelper"]]'``.
            Malformed input is silently ignored so it never blocks the store.

    Returns:
        JSON with memory ID on success, or rejection reason.  Credentials in
        the content (API keys, private keys, passwords in URLs) are replaced
        with ``[REDACTED:<kind>]`` before it is stored; the response then
        lists the kinds under ``"redacted"``.
    """
    with _track("store"):
        return json.dumps(
            _engine.store(
                content,
                project,
                language,
                scope,
                memory_type,
                tags,
                source,
                overwrite,
                agent_id or _engine.cfg.agent_id,
                relations,
            )
        )


@mcp.tool(structured_output=False)
def recall(
    query: str,
    n_results: int = 5,
    project: str = "",
    language: str = "",
    scope: str = "",
    memory_type: str = "",
    reference_date: str = "",
    agent_id: str = "",
) -> str:
    """Recall memories relevant to a query.

    Args:
        query: What to search for (semantic similarity).
        n_results: Maximum number of results to return.
        project: Filter to a specific cortical region (project).
        language: Filter to a specific language.
        scope: Filter to a specific engram cluster (domain scope).
        memory_type: Filter by memory system
            (episodic/semantic/procedural/prospective).
        reference_date: ISO-8601 date for temporal context
            (e.g. "2026-04-12"), in the server's local time. Defaults to now.
        agent_id: Namespace of the calling agent — returns that agent's
            memories plus shared ones.  Without one, only shared memories
            are returned.  Defaults to the server's MYELIN_AGENT_ID setting.

    Returns:
        JSON array of matching memories with scores.
    """
    with _track("recall"):
        ref: datetime | None = None
        if reference_date:
            try:
                ref = datetime.fromisoformat(reference_date)
            except ValueError:
                pass
        # On one line and without indentation: a client's one-line preview of
        # the result then shows the best memory's text, and the agent reads a
        # tenth fewer characters.
        return json.dumps(
            _engine.recall(
                query,
                n_results,
                project,
                language,
                scope,
                memory_type,
                ref,
                agent_id or _engine.cfg.agent_id,
            )
        )


@mcp.tool(structured_output=False)
def forget(memory_id: str) -> str:
    """Remove a specific memory by ID.

    Args:
        memory_id: The ID of the memory to remove.

    Returns:
        JSON confirmation or error.
    """
    with _track("forget"):
        return json.dumps(_engine.forget(memory_id))


@mcp.tool(structured_output=False)
def pin_memory(memory_id: str, priority: int = 1, label: str = "") -> str:
    """Pin a memory so it is always included in recall results.

    Pinned memories model the thalamic relay — sustained activation that
    keeps critical facts always available to the cortex.

    Args:
        memory_id: The ID of the memory to pin.
        priority: 0 = identity/system context, 1 = critical facts.
        label: Optional human-readable label for this pin.

    Returns:
        JSON confirmation.
    """
    with _track("pin"):
        return json.dumps(_engine.pin(memory_id, priority, label))


@mcp.tool(structured_output=False)
def unpin_memory(memory_id: str) -> str:
    """Remove a pinned memory from the thalamic buffer.

    Args:
        memory_id: The ID of the memory to unpin.

    Returns:
        JSON confirmation or not_found.
    """
    with _track("unpin"):
        return json.dumps(_engine.unpin(memory_id))


@mcp.tool(structured_output=False)
def decay_sweep() -> str:
    """Prune stale memories that haven't been accessed recently.

    Removes memories exceeding the idle threshold with low access counts.

    Returns:
        JSON summary of pruned memories.
    """
    with _track("decay_sweep"):
        return json.dumps(_engine.decay_sweep())


@mcp.tool(structured_output=False)
def status() -> str:
    """Show memory system status.

    Returns:
        JSON with memory count and configuration.
    """
    with _track("status"):
        return json.dumps(_engine.status())


@mcp.tool(structured_output=False)
def stats(project: str = "", agent_id: str = "") -> str:
    """KPI dashboard for the memory database.

    Returns counts by memory type, project, scope, knowledge domain, access
    health (hot/warm/cold), age distribution, Hebbian link statistics, and
    a count of decay candidates.  Optionally filter to a specific project or
    agent namespace.

    Args:
        project: Restrict results to this project name (empty = all projects).
        agent_id: Restrict results to this agent namespace (empty = all agents).

    Returns:
        JSON with total, entity_count, relationship_count, pinned_count,
        hebbian stats, by_type, by_project, by_scope, by_region, access,
        age, decay_candidates, and filter.
    """
    with _track("stats"):
        return json.dumps(_engine.stats(project=project, agent_id=agent_id))


@mcp.tool(structured_output=False)
def consolidate() -> str:
    """Replay episodic memories into the semantic network (offline consolidation).

    Extracts entities from stored memories and builds co-occurrence
    relationships in the neocortex — like hippocampal replay during sleep.

    Returns:
        JSON summary of memories replayed, entities found, and relationships created.
    """
    with _track("consolidate"):
        return json.dumps(_engine.consolidate())


@mcp.tool(structured_output=False)
def ingest(
    path: str,
    project: str = "",
    scope: str = "",
    source: str = "ingest",
    recursive: bool = True,
) -> str:
    """Bulk-load memories from a file or directory.

    Supported formats:

    - ``.txt`` / ``.md``: file body stored as one memory.  Optional YAML
      frontmatter (between ``---`` delimiters) sets project, scope, language,
      memory_type, tags, and source for that file.
    - Memories are shared with every agent unless a file names the
      ``agent_id`` they belong to, as the files of ``myelin export`` do.
    - ``.json``: array of objects with a ``"content"`` key (same shape as
      ``myelin export`` output).
    - **directory**: recurse and ingest every supported file found.

    Args:
        path: Absolute or relative path to a file or directory.
        project: Default project tag (overridden by per-file frontmatter).
        scope: Default scope tag (overridden by per-file frontmatter).
        source: Source label for all ingested memories.
        recursive: Descend into subdirectories (default: true).

    Returns:
        JSON summary with stored, skipped, and errors counts.
    """
    with _track("ingest"):
        return json.dumps(
            _engine.ingest(
                path, project=project, scope=scope, source=source, recursive=recursive
            )
        )


@mcp.tool(structured_output=False)
def health() -> str:
    """Lightweight health check — returns ok without initializing stores.

    Returns:
        JSON with status and version.
    """
    return json.dumps({"status": "ok", "version": __version__})


def main() -> None:
    """Run the MCP server (stdio transport)."""
    cfg = _engine.cfg
    suppress_noisy_loggers()
    setup_logging(level=getattr(logging, cfg.log_level))
    cfg.ensure_dirs()
    logger.info(
        "starting myelin server",
        extra={
            "version": __version__,
            "data_dir": str(cfg.data_dir),
            "embedding_model": cfg.embedding_model,
            "cross_encoder_model": cfg.cross_encoder_model,
            "log_level": cfg.log_level,
        },
    )
    signal.signal(signal.SIGTERM, _signal_handler)
    atexit.register(shutdown)
    mcp.run()


if __name__ == "__main__":
    main()
