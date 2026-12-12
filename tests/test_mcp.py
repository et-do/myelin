"""Tests for the MCP server layer: tool wrappers, startup and shutdown.

What the tools do is tested on the engine itself in ``test_engine.py``; a
real stdio session is in ``test_mcp_integration.py``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from unittest.mock import patch

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

import myelin.mcp as server
from myelin.config import MyelinSettings
from myelin.engine import MemoryEngine
from myelin.lock import DataDirLock
from tests.store.damaged_directory import damage


@pytest.fixture(autouse=True)
def _isolate_server(tmp_settings: MyelinSettings) -> None:
    """Point the server's engine at a temp directory for each test."""
    server.configure(tmp_settings)


class TestTools:
    def test_store_and_recall_return_json(self) -> None:
        stored = json.loads(server.store("The linter config lives in pyproject"))
        assert stored["status"] == "stored"
        recalled = json.loads(server.recall("linter config"))
        assert [r["id"] for r in recalled] == [stored["id"]]

    def test_a_recall_result_is_one_line_that_starts_with_the_best_memory(
        self,
    ) -> None:
        """Clients show the start of a result as its preview.  Indented JSON
        made that a lone "[", and an id tells the reader nothing."""
        server.store("The linter config lives in pyproject")
        server.store("Releases are cut on the first Monday of the month")

        result = server.recall("where is the linter config")

        assert result.startswith('[{"content": "The linter config lives in pyproject"')
        assert "\n" not in result

    def test_tools_default_to_configured_agent_id(
        self, tmp_settings: MyelinSettings, engine: MemoryEngine
    ) -> None:
        server.configure(tmp_settings.model_copy(update={"agent_id": "editor-bot"}))
        stored = json.loads(server.store("The linter config lives in pyproject"))
        # Stored in the bot's namespace, so a shared-only recall misses it.
        assert engine.recall("linter config") == []
        recalled = json.loads(server.recall("linter config"))
        assert [r["id"] for r in recalled] == [stored["id"]]

    def test_status_reports_whether_the_decay_timer_runs(self) -> None:
        assert json.loads(server.status())["decay_timer_running"] is False

    def test_health_opens_no_store(self) -> None:
        assert json.loads(server.health())["status"] == "ok"
        assert server._engine._hippocampus is None


class TestResultsArePlainJson:
    """The MCP SDK sends a tool's string result a second time, wrapped as
    ``{"result": "<the string>"}``, unless the tool opts out.  Clients that
    show or read that field got JSON inside a JSON string."""

    def test_no_tool_declares_the_wrapped_result(self) -> None:
        tools = anyio.run(server.mcp.list_tools)
        assert len(tools) >= 11
        assert [t.name for t in tools if t.output_schema is not None] == []

    def test_a_result_is_one_json_document(self) -> None:
        result = anyio.run(server.mcp.call_tool, "health", {})
        assert result.structured_content is None
        assert [block.type for block in result.content] == ["text"]
        assert json.loads(result.content[0].text)["status"] == "ok"


class TestADamagedIndex:
    """The SDK passes a ToolError's text on to the client and replaces any
    other exception with "Error executing tool recall"."""

    def test_the_client_is_told_how_to_repair_it(
        self, tmp_settings: MyelinSettings
    ) -> None:
        damage(tmp_settings.data_dir)
        server.configure(tmp_settings)

        with pytest.raises(ToolError, match="run `myelin reindex`") as refusal:
            anyio.run(server.mcp.call_tool, "recall", {"query": "anything"})

        assert not isinstance(refusal.value, UnexpectedToolError)

    def test_status_still_answers_and_reports_it(
        self, tmp_settings: MyelinSettings
    ) -> None:
        damage(tmp_settings.data_dir)
        server.configure(tmp_settings)

        status = json.loads(server.status())

        assert status["memory_count"] == 24
        assert status["vector_index"].startswith("damaged: 20 ")


class TestADirectoryAnotherProcessKeeps:
    """A call that gives up waiting for another Myelin process says why."""

    def test_the_client_is_told_what_it_waited_for(
        self, tmp_settings: MyelinSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        server.configure(tmp_settings)
        server.store("Stored before the other process takes the directory")
        monkeypatch.setattr("myelin.store.chroma._TURN_WAIT_SECONDS", 0.2)
        other = DataDirLock(tmp_settings.data_dir)
        other.acquire()
        try:
            with pytest.raises(ToolError, match="Another Myelin process") as refusal:
                anyio.run(server.mcp.call_tool, "recall", {"query": "anything"})
        finally:
            other.release()

        assert not isinstance(refusal.value, UnexpectedToolError)
        assert "Try again" in str(refusal.value)


class TestConfigure:
    def test_replaces_the_engine_and_closes_the_old_one(
        self, tmp_settings: MyelinSettings
    ) -> None:
        server.store("Open the stores of the first engine by storing this")
        old = server._engine
        assert old._hippocampus is not None

        server.configure(tmp_settings)

        assert server._engine is not old
        assert old._hippocampus is None


class TestShutdown:
    def test_shutdown_closes_the_stores(self) -> None:
        server.store("Open the stores by storing something to shut down")
        assert server._engine._hippocampus is not None

        server.shutdown()

        assert server._engine._hippocampus is None

    def test_shutdown_twice_and_before_use(self) -> None:
        server.shutdown()
        server.shutdown()

    def test_signal_handler_raises_system_exit(self) -> None:
        with pytest.raises(SystemExit):
            server._signal_handler(15, None)


class TestStartUpRebuildsTheGraph:
    """The every-N-stores trigger counts stores since the process started.

    A server that is restarted before it has stored N memories never
    consolidated, so a graph could stay as an old version had left it: one
    user's still had every entity typed "auto", as 0.2 wrote them.
    """

    def test_a_graph_left_by_an_old_version_is_rebuilt(self) -> None:
        server.store("The scheduler builds a DAG of jobs and the DevOps team owns it")
        graph = server._engine.neocortex
        graph.add_entity("dag", entity_type="auto")
        graph.add_entity("no longer mentioned", entity_type="auto")

        server._start_up_in_background()

        dag = graph.get_entity("dag")
        assert dag is not None and dag["entity_type"] == "technology"
        assert graph.get_entity("devops") is not None
        assert graph.get_entity("no longer mentioned") is None

    def test_left_alone_when_consolidation_is_switched_off(
        self, tmp_settings: MyelinSettings
    ) -> None:
        server.configure(tmp_settings.model_copy(update={"consolidation_interval": 0}))
        server.store("The scheduler builds a DAG of jobs and the DevOps team owns it")
        graph = server._engine.neocortex
        graph.add_entity("kept as it was", entity_type="auto")

        server._start_up_in_background()

        assert graph.get_entity("kept as it was") is not None
        assert graph.get_entity("dag") is None

    def test_a_failing_rebuild_does_not_stop_start_up(self) -> None:
        with patch.object(MemoryEngine, "consolidate", side_effect=RuntimeError):
            server._start_up_in_background()  # must not raise


class TestStartupDoesNotWaitForModels:
    """MCP clients give up on a slow handshake; startup took ~26 s before."""

    def test_importing_server_does_not_load_ml_libraries(self) -> None:
        code = (
            "import sys, myelin.mcp; "
            "heavy = {'torch', 'sentence_transformers', 'chromadb'}; "
            "heavy &= set(sys.modules); "
            "sys.exit(f'loaded at import: {sorted(heavy)}' if heavy else 0)"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr

    def test_lifespan_yields_while_warm_up_is_still_running(self) -> None:
        release = threading.Event()
        started = threading.Event()

        def slow_warm_up(_engine: MemoryEngine) -> None:
            started.set()
            release.wait(timeout=30)

        async def enter_lifespan() -> bool:
            async with server._lifespan(server.mcp):
                return not release.is_set()

        with patch.object(MemoryEngine, "warm_up", slow_warm_up):
            try:
                yielded_before_warm_up_finished = anyio.run(enter_lifespan)
            finally:
                release.set()

        assert yielded_before_warm_up_finished
        assert started.wait(timeout=5)
