"""MCP server integration tests — spawn the real server process and talk JSON-RPC.

These tests use the MCP Python SDK's own stdio_client to connect to a live
``myelin serve`` subprocess.  They validate that the server starts up, responds
to initialize, and that the core MCP tools are callable end-to-end.

Marked with ``@pytest.mark.integration`` so they can be skipped in fast unit
runs with ``pytest -m "not integration"``.  They run in the normal CI suite
because the server starts quickly (warm-up is backgrounded via lifespan).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import anyio
import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client

import myelin


def _server_params(data_dir: Path) -> StdioServerParameters:
    """Build stdio server params pointing at a tmp data directory."""
    env = {**os.environ, "MYELIN_DATA_DIR": str(data_dir)}
    return StdioServerParameters(
        command="uv",
        args=["run", "myelin", "serve"],
        env=env,
    )


@pytest.mark.integration
class TestMcpServerStartup:
    def test_initialize_succeeds(self, tmp_path: Path) -> None:
        """Server responds to MCP initialize with protocol version and name."""

        async def _run() -> tuple[str, str]:
            async with stdio_client(_server_params(tmp_path)) as (r, w):
                async with ClientSession(r, w) as session:
                    result = await session.initialize()
                    info = result.server_info
                    return result.protocol_version, info.name, info.version

        proto, name, version = anyio.run(_run)
        assert proto, "protocol_version should be non-empty"
        assert name == "myelin"
        assert version == myelin.__version__

    def test_tools_list_includes_core_tools(self, tmp_path: Path) -> None:
        """Server exposes the expected set of MCP tools after initialize."""

        async def _run() -> set[str]:
            async with stdio_client(_server_params(tmp_path)) as (r, w):
                async with ClientSession(r, w) as session:
                    await session.initialize()
                    resp = await session.list_tools()
                    return {t.name for t in resp.tools}

        tools = anyio.run(_run)
        expected = {"store", "recall", "forget", "status", "health"}
        assert expected <= tools, f"Missing tools: {expected - tools}"

    def test_health_tool_returns_ok(self, tmp_path: Path) -> None:
        """health tool returns ok without initializing stores."""

        async def _run() -> dict:  # type: ignore[type-arg]
            async with stdio_client(_server_params(tmp_path)) as (r, w):
                async with ClientSession(r, w) as session:
                    await session.initialize()
                    result = await session.call_tool("health", {})
                    return json.loads(result.content[0].text)  # type: ignore[index]

        data = anyio.run(_run)
        assert data["status"] == "ok"
        assert "version" in data

    def test_store_then_recall_round_trip(self, tmp_path: Path) -> None:
        """store followed by recall finds the stored memory via MCP transport."""

        async def _run() -> tuple[str, list[dict]]:  # type: ignore[type-arg]
            async with stdio_client(_server_params(tmp_path)) as (r, w):
                async with ClientSession(r, w) as session:
                    await session.initialize()

                    content = (
                        "The deployment pipeline uses GitHub Actions"
                        " with canary releases"
                    )
                    stored = await session.call_tool(
                        "store",
                        {"content": content, "project": "devops"},
                    )
                    store_data = json.loads(stored.content[0].text)  # type: ignore[index]

                    recalled = await session.call_tool(
                        "recall",
                        {"query": "deployment pipeline", "project": "devops"},
                    )
                    recall_data = json.loads(recalled.content[0].text)  # type: ignore[index]
                    return store_data["status"], recall_data

        status, results = anyio.run(_run)
        assert status == "stored"
        assert len(results) >= 1
        assert any("canary" in r["content"] for r in results)

    def test_status_includes_decay_timer_info(self, tmp_path: Path) -> None:
        """status tool response includes decay timer field."""

        async def _run() -> dict:  # type: ignore[type-arg]
            # Pass a non-zero interval so the timer actually starts.
            env = {
                **os.environ,
                "MYELIN_DATA_DIR": str(tmp_path),
                "MYELIN_DECAY_INTERVAL_HOURS": "24",
            }
            params = StdioServerParameters(
                command="uv", args=["run", "myelin", "serve"], env=env
            )
            async with stdio_client(params) as (r, w):
                async with ClientSession(r, w) as session:
                    await session.initialize()
                    result = await session.call_tool("status", {})
                    return json.loads(result.content[0].text)  # type: ignore[index]

        data = anyio.run(_run)
        assert "decay_timer_running" in data, (
            "status response is missing 'decay_timer_running' key"
        )
        # Timer should be running; lifespan starts it (non-zero interval configured)
        assert data["decay_timer_running"] is True


@pytest.mark.integration
class TestMcpConcurrentCalls:
    def test_overlapping_tool_calls_all_succeed(self, tmp_path: Path) -> None:
        """Tool calls run on worker threads and may overlap; none may fail."""
        topics = ["billing", "search", "auth", "deploys", "logging", "caching"]

        async def _run() -> tuple[list[dict], list[bool], dict]:  # type: ignore[type-arg]
            async with stdio_client(_server_params(tmp_path)) as (r, w):
                async with ClientSession(r, w) as session:
                    await session.initialize()
                    stored: list[dict] = [{}] * len(topics)  # type: ignore[type-arg]
                    errors: list[bool] = []

                    async def call(i: int | None, name: str, args: dict) -> None:  # type: ignore[type-arg]
                        result = await session.call_tool(name, args)
                        errors.append(bool(result.is_error))
                        if i is not None:
                            stored[i] = json.loads(result.content[0].text)  # type: ignore[union-attr]

                    async with anyio.create_task_group() as tg:
                        for i, topic in enumerate(topics):
                            content = (
                                f"Note {i}: the {topic} service owner rotates "
                                f"on-call every {i + 2} weeks."
                            )
                            tg.start_soon(call, i, "store", {"content": content})
                    async with anyio.create_task_group() as tg:
                        for item, topic in zip(stored, topics):
                            tg.start_soon(
                                call, None, "pin_memory", {"memory_id": item["id"]}
                            )
                            tg.start_soon(
                                call, None, "recall", {"query": f"who owns {topic}"}
                            )
                        tg.start_soon(call, None, "decay_sweep", {})
                    status = await session.call_tool("status", {})
                    return stored, errors, json.loads(status.content[0].text)  # type: ignore[union-attr]

        stored, errors, status = anyio.run(_run)
        assert [s["status"] for s in stored] == ["stored"] * len(topics)
        assert not any(errors)
        assert status["memory_count"] == len(topics)
        assert status["pinned_count"] == len(topics)
