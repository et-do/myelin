"""Tests for myelin.ui — graph data builder and browser dashboard server."""

from __future__ import annotations

import argparse
import json
import threading
import urllib.request
from pathlib import Path

import pytest

from myelin.engine import MemoryEngine
from myelin.store.neocortex import SemanticNetwork

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def net(tmp_path: Path) -> SemanticNetwork:
    """SemanticNetwork backed by a temp SQLite DB, pre-populated."""
    sn = SemanticNetwork(db_path=tmp_path / "neocortex.db")

    # Build a small graph:
    #   jwt ─── auth ─── oauth   (weight 2 for jwt-auth)
    #   auth ─── security
    sn.add_relationship("jwt", "auth", weight=2.0)
    sn.add_relationship("jwt", "auth", weight=2.0)  # Hebbian bump → 4.0
    sn.add_relationship("oauth", "auth", weight=1.5)
    sn.add_relationship("auth", "security", weight=1.0)

    return sn


# ---------------------------------------------------------------------------
# SemanticNetwork.get_graph
# ---------------------------------------------------------------------------


class TestGetGraph:
    def test_returns_nodes_and_edges_keys(self, net: SemanticNetwork) -> None:
        g = net.get_graph()
        assert "nodes" in g
        assert "edges" in g

    def test_nodes_have_required_fields(self, net: SemanticNetwork) -> None:
        g = net.get_graph()
        for node in g["nodes"]:
            assert "id" in node
            assert "entity_type" in node

            assert "degree" in node

    def test_edges_have_required_fields(self, net: SemanticNetwork) -> None:
        g = net.get_graph()
        for edge in g["edges"]:
            assert "source" in edge
            assert "target" in edge
            assert "weight" in edge

    def test_all_fixture_nodes_present(self, net: SemanticNetwork) -> None:
        g = net.get_graph()
        ids = {n["id"] for n in g["nodes"]}
        assert {"jwt", "auth", "oauth", "security"} <= ids

    def test_auth_has_highest_degree(self, net: SemanticNetwork) -> None:
        g = net.get_graph()
        by_degree = {n["id"]: n["degree"] for n in g["nodes"]}
        # auth is connected to jwt, oauth, security → degree 3
        assert by_degree["auth"] == 3

    def test_min_weight_filters_edges(self, net: SemanticNetwork) -> None:
        # Only jwt-auth edge has weight >= 4.0 after two adds
        g = net.get_graph(min_weight=4.0)
        assert all(e["weight"] >= 4.0 for e in g["edges"])

    def test_min_weight_filters_isolated_nodes(self, net: SemanticNetwork) -> None:
        # With high min_weight, nodes only connected by low-weight edges disappear
        g = net.get_graph(min_weight=4.0)
        ids = {n["id"] for n in g["nodes"]}
        # security and oauth have weight < 4 → not in filtered graph
        assert "security" not in ids
        assert "oauth" not in ids

    def test_limit_nodes_caps_result(self, net: SemanticNetwork) -> None:
        g = net.get_graph(limit_nodes=2)
        assert len(g["nodes"]) <= 2

    def test_limit_nodes_prefers_high_degree(self, net: SemanticNetwork) -> None:
        g = net.get_graph(limit_nodes=1)
        # auth has the highest degree, should be kept
        assert g["nodes"][0]["id"] == "auth"

    def test_empty_graph_returns_empty(self, tmp_path: Path) -> None:
        sn = SemanticNetwork(db_path=tmp_path / "empty.db")
        g = sn.get_graph()
        assert g == {"nodes": [], "edges": []}

    def test_edges_only_between_selected_nodes(self, net: SemanticNetwork) -> None:
        g = net.get_graph(limit_nodes=2)
        node_ids = {n["id"] for n in g["nodes"]}
        for e in g["edges"]:
            assert e["source"] in node_ids
            assert e["target"] in node_ids


# ---------------------------------------------------------------------------
# cmd_graph — HTTP serving
# ---------------------------------------------------------------------------


class TestCmdGraph:
    def test_graph_html_served(self, engine: MemoryEngine) -> None:
        """The page shows the graph of what is stored now, consolidated or not."""
        import socket
        import time

        from myelin.cli.operations import cmd_graph

        # Stored but never consolidated: the page must not depend on someone
        # having run consolidation first.
        engine.store("ChromaDB keeps the vectors and JWT signs every request")

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        args = argparse.Namespace(port=port, min_weight=0.0, limit=300, no_open=True)

        # Daemon thread: the server runs until the test process exits.
        t = threading.Thread(target=cmd_graph, args=(args, engine), daemon=True)
        t.start()
        # Wait for the port, not a fixed time: under a loaded test run the
        # server thread can take several seconds to import and bind.
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.1)

        resp = urllib.request.urlopen(f"http://127.0.0.1:{port}", timeout=10)
        body = resp.read().decode("utf-8")
        assert "myelin" in body
        data = json.loads(body.split("/*APP_DATA*/")[1].split(";")[0].rstrip())
        nodes = {n["id"]: n["entity_type"] for n in data["graph"]["nodes"]}
        assert nodes == {"chromadb": "technology", "jwt": "technology"}
        assert data["stats"]["total"] == 1
        assert "ChromaDB" in data["all_memories"][0]["content"]
        # The memory mentions both entities, so each node links back to it.
        assert set(data["graph"]["memories"]) == {"chromadb", "jwt"}

    def test_graph_html_contains_d3_script(self) -> None:
        """Smoke test: HTML template loads D3 from CDN."""
        import importlib.resources

        ref = importlib.resources.files("myelin.ui").joinpath("graph.html")
        html = ref.read_text(encoding="utf-8")
        assert "d3" in html.lower()
        assert "forceSimulation" in html
        assert "APP_DATA" in html


def test_graph_page_has_a_colour_for_every_stored_entity_type() -> None:
    """Types without a colour all render as "concept", hiding the typing."""
    import re
    from pathlib import Path

    import myelin.ui
    from myelin.store import consolidation

    stored = set(consolidation._SPACY_TYPE_MAP.values())
    stored |= {
        etype
        for _, etype in consolidation._regex_typed_entities(
            'Kai Tanaka uses ChromaDB with JWT and "pattern separation"'
        )
    }
    html = (Path(myelin.ui.__file__).parent / "graph.html").read_text()
    block = re.search(r"const ET_COLOURS = \{(.*?)\};", html, re.S)
    assert block is not None
    coloured = set(re.findall(r"(\w+):\"#", block.group(1)))
    assert stored <= coloured, f"no colour for: {sorted(stored - coloured)}"
