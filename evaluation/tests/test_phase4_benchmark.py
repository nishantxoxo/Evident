import asyncio
import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

import evaluation.phase4_benchmark as benchmark
from evaluation.metrics import metrics_for_ranking
from app.models.chunk_embedding import ChunkEmbedding
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.user import User
from app.models.workspace import Workspace
from app.services.retrieval.rrf import ReciprocalRankFusionResult


class BenchmarkState:
    def __init__(self) -> None:
        self.users: list[User] = []
        self.workspaces: list[Workspace] = []
        self.documents: list[Document] = []
        self.chunks: list[DocumentChunk] = []
        self.embeddings: list[ChunkEmbedding] = []
        self.cleanup_tables: list[str] = []
        self.retrieval_calls: list[tuple[str, uuid.UUID, object, int]] = []
        self.encoded_documents: list[str] = []
        self.reranker_calls: list[tuple[str, list[str]]] = []
        self.disposed = False


class FakeSession:
    def __init__(self, state: BenchmarkState) -> None:
        self.state = state

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc_info):
        return None

    def add(self, row) -> None:
        if isinstance(row, User):
            self.state.users.append(row)
        elif isinstance(row, Workspace):
            self.state.workspaces.append(row)
        elif isinstance(row, Document):
            self.state.documents.append(row)
        elif isinstance(row, DocumentChunk):
            self.state.chunks.append(row)
        elif isinstance(row, ChunkEmbedding):
            self.state.embeddings.append(row)

    async def flush(self) -> None:
        for index, chunk in enumerate(self.state.chunks, start=1):
            if chunk.id is None:
                chunk.id = uuid.UUID(int=index)

    async def commit(self) -> None:
        return None

    async def execute(self, statement) -> None:
        table_name = statement.table.name
        self.state.cleanup_tables.append(table_name)
        if table_name == Workspace.__tablename__:
            self.state.workspaces.clear()
            self.state.documents.clear()
            self.state.chunks.clear()
            self.state.embeddings.clear()
        elif table_name == User.__tablename__:
            self.state.users.clear()


def install_benchmark_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_retrieval: bool = False,
) -> BenchmarkState:
    state = BenchmarkState()
    settings = SimpleNamespace(
        reranker_enabled=True,
        reranker_model_name="test-reranker",
        reranker_model_revision="test-revision",
        reranker_device="cpu",
        embedding_device="cpu",
        fts_language="english",
        semantic_candidate_count=30,
        keyword_candidate_count=30,
        rrf_constant=60,
        fused_candidate_count=30,
        rerank_candidate_count=20,
    )
    identity = SimpleNamespace(
        model_name="test-embedding",
        model_revision="test-revision",
        dimensions=1,
        preprocessing_version="test",
        normalization_config="l2",
    )

    async def fake_dispose() -> None:
        state.disposed = True

    class FakeEmbeddingService:
        def __init__(self, _settings) -> None:
            pass

        def encode_documents(self, texts: list[str]) -> list[list[float]]:
            state.encoded_documents.extend(texts)
            return [[float(index)] for index, _ in enumerate(texts)]

        def encode_query(self, _query: str) -> list[float]:
            return [0.5]

    class FakeRerankerService:
        def __init__(self, _settings) -> None:
            pass

        def score_pairs(self, query: str, passages: list[str]) -> list[float]:
            state.reranker_calls.append((query, list(passages)))
            return [float(index) for index in range(len(passages))]

    monkeypatch.setattr(benchmark, "get_settings", lambda: settings)
    monkeypatch.setattr(benchmark, "get_embedding_identity", lambda _settings: identity)
    monkeypatch.setattr(benchmark, "EmbeddingService", FakeEmbeddingService)
    monkeypatch.setattr(benchmark, "RerankerService", FakeRerankerService)
    monkeypatch.setattr(
        benchmark,
        "AsyncSessionLocal",
        lambda: FakeSession(state),
    )
    monkeypatch.setattr(
        benchmark,
        "engine",
        SimpleNamespace(dispose=fake_dispose),
    )

    async def fake_semantic_search(_session, workspace_id, query_vector, _identity, top_k):
        state.retrieval_calls.append(("vector", workspace_id, query_vector, top_k))
        if fail_retrieval:
            raise RuntimeError("controlled retrieval failure")
        return candidate_results(state, top_k, "vector")

    async def fake_keyword_search(
        _session,
        workspace_id,
        query,
        _search_config,
        top_k,
    ):
        state.retrieval_calls.append(("keyword", workspace_id, query, top_k))
        return candidate_results(state, top_k, "keyword")

    monkeypatch.setattr(benchmark, "semantic_search", fake_semantic_search)
    monkeypatch.setattr(benchmark, "keyword_search", fake_keyword_search)
    return state


def candidate_results(
    current_state: BenchmarkState,
    top_k: int,
    mode: str,
) -> list[dict]:
    chunks = list(current_state.chunks)
    ordered = chunks if mode == "vector" else list(reversed(chunks))
    return [
        {
            "chunk_id": chunk.id,
            "content": chunk.content,
            "similarity_score": float(len(ordered) - index),
            "keyword_score": float(len(ordered) - index),
        }
        for index, chunk in enumerate(ordered[:top_k])
    ]


def test_evaluate_maps_snapshots_runs_all_modes_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = install_benchmark_fakes(monkeypatch)
    dataset = json.loads(benchmark.DATASET.read_text(encoding="utf-8"))

    report = asyncio.run(benchmark.evaluate())

    assert report["query_count"] == len(dataset["queries"])
    assert report["chunk_count"] == len(dataset["chunks"])
    assert report["evaluation_corpus"]["chunk_ids"] == [
        chunk["id"] for chunk in dataset["chunks"]
    ]
    assert set(report["aggregate_metrics"]) == {
        "vector",
        "keyword",
        "hybrid",
        "hybrid_reranked",
    }
    expected_metrics = {
        "recall_at_5",
        "precision_at_5",
        "mrr_full",
        "mrr_at_5",
        "ndcg_at_5",
    }
    all_snapshot_ids = {chunk["id"] for chunk in dataset["chunks"]}
    for query in report["per_query"]:
        assert set(query["modes"]) == set(report["aggregate_metrics"])
        for mode_result in query["modes"].values():
            assert set(mode_result["metrics"]) == expected_metrics
            assert set(mode_result["ranked_chunk_ids"]) == all_snapshot_ids
    expected_first_query = metrics_for_ranking(
        [chunk["id"] for chunk in dataset["chunks"]],
        report["per_query"][0]["grades"],
        5,
    )
    assert (
        report["per_query"][0]["modes"]["vector"]["metrics"]
        == expected_first_query
    )
    for mode, aggregate in report["aggregate_metrics"].items():
        for metric_name in expected_metrics:
            expected_average = sum(
                query["modes"][mode]["metrics"][metric_name]
                for query in report["per_query"]
            ) / len(report["per_query"])
            assert aggregate[metric_name] == pytest.approx(expected_average)
    assert report["per_query"][0]["modes"]["vector"]["ranked_chunk_ids"] == [
        chunk["id"] for chunk in dataset["chunks"]
    ]
    assert report["per_query"][0]["modes"]["keyword"]["ranked_chunk_ids"] == [
        chunk["id"] for chunk in reversed(dataset["chunks"])
    ]
    assert state.encoded_documents == [
        chunk["content"] for chunk in dataset["chunks"]
    ]
    assert len(state.retrieval_calls) == len(dataset["queries"]) * 2
    for index in range(0, len(state.retrieval_calls), 2):
        vector_call, keyword_call = state.retrieval_calls[index : index + 2]
        assert vector_call[0] == "vector"
        assert keyword_call[0] == "keyword"
        assert vector_call[1] == keyword_call[1]
        assert vector_call[2] == [0.5]
        assert keyword_call[2] == dataset["queries"][index // 2]["query"]
        assert vector_call[3] == 30
        assert keyword_call[3] == 30
    assert len(state.reranker_calls) == len(dataset["queries"])
    assert state.cleanup_tables == ["workspaces", "users"]
    assert not state.users
    assert not state.workspaces
    assert not state.documents
    assert not state.chunks
    assert not state.embeddings
    assert state.disposed


def test_evaluate_cleans_up_after_retrieval_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = install_benchmark_fakes(monkeypatch, fail_retrieval=True)

    with pytest.raises(RuntimeError, match="controlled retrieval failure"):
        asyncio.run(benchmark.evaluate())

    assert state.cleanup_tables == ["workspaces", "users"]
    assert not state.users
    assert not state.workspaces
    assert not state.documents
    assert not state.chunks
    assert not state.embeddings
    assert state.disposed


def test_evaluation_ties_use_stable_snapshot_ids() -> None:
    id_b = uuid.UUID(int=2)
    id_a = uuid.UUID(int=1)
    chunk_ids = {id_b: "snapshot-b", id_a: "snapshot-a"}
    expected = [id_a, id_b]
    vectors = [
        {"chunk_id": id_b, "similarity_score": 0.5},
        {"chunk_id": id_a, "similarity_score": 0.5},
    ]
    keywords = [
        {"chunk_id": id_b, "keyword_score": 0.5},
        {"chunk_id": id_a, "keyword_score": 0.5},
    ]
    fused = [
        ReciprocalRankFusionResult(
            chunk_id=chunk_id,
            rrf_score=0.1,
            semantic_rank=1,
            keyword_rank=1,
            semantic_score=None,
            keyword_score=None,
            metadata={},
        )
        for chunk_id in (id_b, id_a)
    ]

    assert [
        result["chunk_id"]
        for result in benchmark._stable_vector_order(vectors, chunk_ids)
    ] == expected
    assert [
        result["chunk_id"]
        for result in benchmark._stable_keyword_order(keywords, chunk_ids)
    ] == expected
    assert [
        result.chunk_id
        for result in benchmark._stable_fused_order(fused, chunk_ids)
    ] == expected
    assert [
        result.chunk_id
        for result in benchmark._stable_reranked_order(
            fused,
            {id_b: 0.8, id_a: 0.8},
            chunk_ids,
        )
    ] == expected
