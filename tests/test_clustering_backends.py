# SPDX-FileCopyrightText: 2026 Julen Gamboa <j.a.r.gamboa@gmail.com>
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests for the concrete clustering backends + the router.

Focus: availability + dispatch logic. Real-cluster integration
tests (running SBM on a real graph) live in a separate slow-test
module; this file uses synthetic data and fake backends.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import pytest

from nuthatch.cli import _compute_community_centroids
from nuthatch.clustering.backends.embeddings import EmbeddingsBackend
from nuthatch.clustering.backends.leiden import LeidenBackend
from nuthatch.clustering.backends.sbm import SBMBackend
from nuthatch.clustering.persist import (
    load_community_centroids,
    load_community_index,
    persist_communities,
)
from nuthatch.clustering.protocol import (
    BackendLocation,
    ClusteringRequest,
    ClusteringResponse,
    Rigor,
)
from nuthatch.clustering.router import ClusteringRouter
from nuthatch.corpus.layout import init_corpus
from nuthatch.mcp.server import NuthatchMCPServer


def _nx_snapshot() -> bytes:
    g: nx.Graph = nx.karate_club_graph()
    payload = nx.node_link_data(g, edges="edges")
    return json.dumps(payload, default=str).encode("utf-8")


def _embeddings_snapshot(n: int = 8, dim: int = 4) -> bytes:
    return json.dumps(
        {
            "node_ids": [f"chunk{i}" for i in range(n)],
            "embeddings": [[float(i + d) for d in range(dim)] for i in range(n)],
        }
    ).encode("utf-8")


class TestEmbeddingsBackend:
    def test_available_with_sklearn(self) -> None:
        # sklearn is pulled transitively; expect True in this venv.
        assert EmbeddingsBackend().available()

    def test_partition_shape(self) -> None:
        backend = EmbeddingsBackend(n_clusters=3)
        req = ClusteringRequest(
            graph_snapshot=_embeddings_snapshot(),
            rigor=Rigor.EMBEDDINGS_ONLY,
        )
        rv = backend.cluster(req)
        assert rv.rigor_used is Rigor.EMBEDDINGS_ONLY
        assert rv.backend_used == "embeddings_kmeans"
        assert len(rv.partition) == 8
        # 3 clusters or fewer (k may be reduced if n_points smaller).
        assert max(rv.partition.values()) < 3


class TestLeidenBackend:
    def test_available(self) -> None:
        # leidenalg + igraph were installed for this sprint.
        assert LeidenBackend().available()

    def test_clusters_karate(self) -> None:
        backend = LeidenBackend()
        req = ClusteringRequest(graph_snapshot=_nx_snapshot(), rigor=Rigor.HEURISTIC)
        rv = backend.cluster(req)
        assert rv.rigor_used is Rigor.HEURISTIC
        assert rv.backend_used == "leiden"
        # Karate club has 34 nodes.
        assert len(rv.partition) == 34
        # Expect at least 2 communities, no more than 10 on a 34-node graph.
        n_communities = len(set(rv.partition.values()))
        assert 2 <= n_communities <= 10


class TestSBMBackendAvailability:
    def test_available_reflects_graph_tool_import(self) -> None:
        # graph_tool is in the conda env, not the uv venv; expect False
        # unless the test runner happens to have access. Don't assert
        # the value, just exercise the path.
        SBMBackend().available()


class _FakeBackend:
    def __init__(self, name: str, rigor: Rigor, available: bool) -> None:
        self.name = name
        self.rigor = rigor
        self.location = BackendLocation.LOCAL
        self._available = available

    def available(self) -> bool:
        return self._available

    def cluster(self, request: ClusteringRequest) -> ClusteringResponse:
        return ClusteringResponse(
            partition={"a": 0},
            rigor_used=self.rigor,
            runtime_seconds=0.0,
            backend_used=self.name,
        )


class TestCommunityPersistence:
    def test_graph_ids_match_bare_vector_and_metadata_ids(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: a normal CLI partition must yield searchable centroids and title labels."""

        class Collection:
            def __init__(self) -> None:
                self.vectors = {"a": [[1.0, 0.0]], "b": [[0.0, 1.0]]}

            def get(self, *, where, include):
                assert include == ["embeddings"]
                return {"embeddings": self.vectors.get(where["doc_id"], [])}

        class Store:
            def __init__(self, *_args, **_kwargs) -> None:
                pass

            def _ensure_collection(self):
                return Collection()

        monkeypatch.setattr("nuthatch.embed.store.ChromaVectorStore", Store)
        layout = init_corpus(tmp_path / "corpus")
        partition = {"doc::a": 0, "doc::b": 0}
        centroids = _compute_community_centroids(layout=layout, partition=partition)
        graph = nx.Graph()
        graph.add_nodes_from(partition)
        persist_communities(
            layout=layout,
            response=ClusteringResponse(
                partition=partition,
                rigor_used=Rigor.HEURISTIC,
                runtime_seconds=0.0,
                backend_used="leiden",
            ),
            graph=graph,
            paper_metadata={
                "a": {"title": "Population Genetics"},
                "b": {"title": "Population Ecology"},
            },
            centroids=centroids,
        )
        index = load_community_index(layout)
        saved = load_community_centroids(layout)
        assert index is not None
        assert index.labels[0] == "population genetics ecology"
        assert saved is not None
        matrix, ids = saved
        assert ids == [0]
        assert matrix.tolist() == [[0.5, 0.5]]

        class Encoder:
            def encode(self, _texts):
                return [[1.0, 1.0]]

        server = NuthatchMCPServer(layout, retriever=SimpleNamespace(embedder=Encoder()))
        reply = server.call_tool("community_search", {"query": "population"})
        community = json.loads(reply["content"][0]["text"])[0]
        assert community["community_id"] == 0
        assert community["n_members"] == 2
        assert community["label"] == "population genetics ecology"


class TestClusteringRouter:
    def test_picks_highest_available(self) -> None:
        router = ClusteringRouter(
            backends=[
                _FakeBackend("sbm", Rigor.PRINCIPLED, available=False),
                _FakeBackend("leiden", Rigor.HEURISTIC, available=True),
                _FakeBackend("emb", Rigor.EMBEDDINGS_ONLY, available=True),
            ]
        )
        req = ClusteringRequest(graph_snapshot=b"{}", rigor=Rigor.PRINCIPLED)
        rv = router.cluster(req)
        assert rv.backend_used == "leiden"
        assert "downgraded" in (rv.notes or "")

    def test_picks_principled_when_available(self) -> None:
        router = ClusteringRouter(
            backends=[
                _FakeBackend("sbm", Rigor.PRINCIPLED, available=True),
                _FakeBackend("leiden", Rigor.HEURISTIC, available=True),
            ]
        )
        req = ClusteringRequest(graph_snapshot=b"{}", rigor=Rigor.PRINCIPLED)
        rv = router.cluster(req)
        assert rv.backend_used == "sbm"
        # No downgrade note because we got the requested rigor.
        assert "downgraded" not in (rv.notes or "")

    def test_respects_ceiling(self) -> None:
        # User requested HEURISTIC; router should NOT promote to PRINCIPLED.
        router = ClusteringRouter(
            backends=[
                _FakeBackend("sbm", Rigor.PRINCIPLED, available=True),
                _FakeBackend("leiden", Rigor.HEURISTIC, available=True),
            ]
        )
        req = ClusteringRequest(graph_snapshot=b"{}", rigor=Rigor.HEURISTIC)
        rv = router.cluster(req)
        assert rv.backend_used == "leiden"

    def test_no_backend_raises(self) -> None:
        router = ClusteringRouter(
            backends=[
                _FakeBackend("emb", Rigor.EMBEDDINGS_ONLY, available=False),
            ]
        )
        req = ClusteringRequest(graph_snapshot=b"{}", rigor=Rigor.PRINCIPLED)
        with pytest.raises(RuntimeError, match="no clustering backend"):
            router.cluster(req)
