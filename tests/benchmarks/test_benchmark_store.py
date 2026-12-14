"""The store a benchmark question is asked of is one a user could have.

Both runners store every session with ``store()`` and then build the entity
graph with the consolidation step the server runs, which reads the stored
chunks.  They used to build a graph of their own, from whole sessions, in
which two names were linked for being anywhere in the same conversation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import benchmarks.locomo.run as locomo
import benchmarks.longmemeval.run as longmemeval
from myelin.config import MyelinSettings
from myelin.store.consolidation import replay
from myelin.store.hippocampus import Hippocampus
from myelin.store.neocortex import SemanticNetwork
from tests.store.peer_process import WordHashEmbedder

# A conversation long enough for several chunks.  ChromaDB and FastMCP are
# named together at its start, PostgreSQL only at its end.
TURNS = [
    "We moved the vector index to ChromaDB and put FastMCP in front of it.",
    *(
        f"Step {n} of the failover runbook moves replica {n} to the standby region."
        for n in range(60)
    ),
    "The billing tables stay in PostgreSQL until the next quarter.",
]


@pytest.fixture()
def store_and_network(tmp_path: Path) -> tuple[Hippocampus, SemanticNetwork]:
    cfg = MyelinSettings(data_dir=tmp_path / "data")
    network = SemanticNetwork(db_path=tmp_path / "network.db", cfg=cfg)
    store = Hippocampus(
        cfg=cfg,
        ephemeral=True,
        embedder=WordHashEmbedder(),
        semantic_network=network,
    )
    return store, network


def _linked(network: SemanticNetwork, name: str) -> set[str]:
    """The names *name* is linked to for being mentioned together."""
    return {
        edge["object"] if edge["subject"] == name else edge["subject"]
        for edge in network.get_relationships(name, "co_occurs")
    }


def _edges(network: SemanticNetwork) -> set[tuple[Any, ...]]:
    return {
        (edge["subject"], edge["predicate"], edge["object"], edge["weight"])
        for name in ("chromadb", "fastmcp", "postgresql")
        for edge in network.get_relationships(name)
    }


def _check(store: Hippocampus, network: SemanticNetwork, tmp_path: Path) -> None:
    assert store.count() > 2  # the conversation is in several chunks
    # Named in one chunk: linked.  Named sixty sentences apart: not linked.
    assert "fastmcp" in _linked(network, "chromadb")
    assert "postgresql" not in _linked(network, "chromadb")
    # It is the graph consolidation makes of what is stored, and nothing else.
    expected = SemanticNetwork(db_path=tmp_path / "expected.db", cfg=MyelinSettings())
    replay(store.get_all_content(), expected)
    assert _edges(network) == _edges(expected) != set()
    assert network.entity_count() == expected.entity_count()


def test_longmemeval_asks_a_store_that_was_consolidated(
    store_and_network: tuple[Hippocampus, SemanticNetwork], tmp_path: Path
) -> None:
    store, network = store_and_network
    instance = {
        "haystack_session_ids": ["s1"],
        "haystack_dates": ["2026/11/02 (Mon) 10:00"],
        "haystack_sessions": [
            [
                {"role": "assistant" if n % 2 else "user", "content": turn}
                for n, turn in enumerate(TURNS)
            ]
        ],
    }

    longmemeval.fill(store, network, instance)

    _check(store, network, tmp_path)


def test_locomo_asks_a_store_that_was_consolidated(
    store_and_network: tuple[Hippocampus, SemanticNetwork], tmp_path: Path
) -> None:
    store, network = store_and_network
    sessions = [
        {
            "session_num": 1,
            "date": "1:56 pm on 8 May, 2023",
            "dialogs": [
                {"speaker": "Caroline" if n % 2 else "Melanie", "text": turn}
                for n, turn in enumerate(TURNS)
            ],
        }
    ]

    locomo.fill(store, network, sessions)

    _check(store, network, tmp_path)
