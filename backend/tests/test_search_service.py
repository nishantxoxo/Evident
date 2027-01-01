import uuid
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.core.exceptions import EmbeddingError
from app.db.session import get_db_session
from app.main import app
from app.schemas.search import (
    SemanticSearchRequest,
    SemanticSearchResponse,
    SemanticSearchResult,
)
from app.services.retrieval import search_service as search_service_module
from app.services.retrieval.search_service import SearchService


WORKSPACE_ID = uuid.UUID(int=100)
DOCUMENT_ID = uuid.UUID(int=200)
CHUNK_A_ID = uuid.UUID(int=1)
CHUNK_B_ID = uuid.UUID(int=2)


def search_result(
    chunk_id: uuid.UUID,
    *,
    similarity_score: float | None = None,
    keyword_score: float | None = None,
) -> dict:
    return {
        "document_id": DOCUMENT_ID,
        "chunk_id": chunk_id,
        "filename": f"{chunk_id}.pdf",
        "chunk_index": 0,
        "content": f"content for {chunk_id}",
        "page_start": 1,
        "page_end": 1,
        "char_start": 0,
        "char_end": 20,
        "section_path": None,
        "similarity_score": similarity_score,
        "model_name": "test-embedding",
        "model_revision": "test-revision",
        "keyword_score": keyword_score,
    }


class FakeSession:
    def __init__(self, *, workspace_exists: bool = True) -> None:
        self.workspace_exists = workspace_exists
        self.get_calls: list[tuple[type, uuid.UUID]] = []

    async def get(self, model: type, row_id: uuid.UUID):
        self.get_calls.append((model, row_id))
        return object() if self.workspace_exists else None


class SearchHarness:
    def __init__(self) -> None:
        self.workspace_document_count = 2
        self.any_embedding_count = 2
        self.compatible_embedding_count = 2
        self.completed_embedding_count = 2
        self.embedding_error: Exception | None = None
        self.reranker_error: Exception | None = None
        self.reranker_scores = [0.1, 0.9]
        self.workspace_document_calls: list[tuple[uuid.UUID, list[uuid.UUID] | None]] = []
        self.embedding_count_calls: list[tuple[uuid.UUID, list[uuid.UUID] | None]] = []
        self.completed_count_calls: list[tuple[uuid.UUID, list[uuid.UUID] | None]] = []
        self.keyword_calls: list[tuple[uuid.UUID, str, int, list[uuid.UUID] | None]] = []
        self.semantic_calls: list[tuple[uuid.UUID, list[float], int, list[uuid.UUID] | None]] = []
        self.reranker_calls: list[tuple[str, list[str]]] = []
        self.identity = SimpleNamespace(
            model_name="test-embedding",
            model_revision="test-revision",
            dimensions=384,
            preprocessing_version="test",
            normalization_config="l2",
        )
        self.semantic_results = [
            search_result(CHUNK_A_ID, similarity_score=0.9),
            search_result(CHUNK_B_ID, similarity_score=0.8),
        ]
        self.keyword_results = [
            search_result(CHUNK_B_ID, keyword_score=0.7),
            search_result(CHUNK_A_ID, keyword_score=0.6),
        ]


def install_search_fakes(monkeypatch, harness: SearchHarness) -> None:
    settings = Settings(
        _env_file=None,
        semantic_candidate_count=10,
        keyword_candidate_count=10,
        fused_candidate_count=10,
        rerank_candidate_count=10,
    )
    monkeypatch.setattr(
        search_service_module,
        "get_embedding_identity",
        lambda _settings: harness.identity,
    )

    async def count_workspace_documents(_session, workspace_id, document_ids):
        harness.workspace_document_calls.append((workspace_id, document_ids))
        return harness.workspace_document_count

    async def count_embedding_configurations(
        _session,
        workspace_id,
        _identity,
        document_ids,
    ):
        harness.embedding_count_calls.append((workspace_id, document_ids))
        return harness.any_embedding_count, harness.compatible_embedding_count

    async def count_completed_embeddings(
        _session,
        workspace_id,
        _identity,
        document_ids,
    ):
        harness.completed_count_calls.append((workspace_id, document_ids))
        return harness.completed_embedding_count

    async def fake_keyword_search(
        _session,
        workspace_id,
        query,
        _search_config,
        top_k,
        document_ids,
    ):
        harness.keyword_calls.append(
            (workspace_id, query, top_k, document_ids)
        )
        return harness.keyword_results

    async def fake_semantic_search(
        _session,
        workspace_id,
        query_vector,
        _identity,
        top_k,
        document_ids,
    ):
        harness.semantic_calls.append(
            (workspace_id, query_vector, top_k, document_ids)
        )
        return harness.semantic_results

    class FakeEmbeddingService:
        def __init__(self, _settings) -> None:
            pass

        def encode_query(self, query: str) -> list[float]:
            if harness.embedding_error is not None:
                raise harness.embedding_error
            return [0.25, 0.75]

    class FakeRerankerService:
        def __init__(self, _settings) -> None:
            pass

        def score_pairs(self, query: str, passages: list[str]) -> list[float]:
            harness.reranker_calls.append((query, passages))
            if harness.reranker_error is not None:
                raise harness.reranker_error
            return harness.reranker_scores

    monkeypatch.setattr(
        search_service_module,
        "count_workspace_documents",
        count_workspace_documents,
    )
    monkeypatch.setattr(
        search_service_module,
        "count_embedding_configurations",
        count_embedding_configurations,
    )
    monkeypatch.setattr(
        search_service_module,
        "count_completed_embeddings",
        count_completed_embeddings,
    )
    monkeypatch.setattr(search_service_module, "keyword_search", fake_keyword_search)
    monkeypatch.setattr(search_service_module, "semantic_search", fake_semantic_search)
    monkeypatch.setattr(
        search_service_module,
        "EmbeddingService",
        FakeEmbeddingService,
    )
    monkeypatch.setattr(
        search_service_module,
        "RerankerService",
        FakeRerankerService,
    )
    harness.settings = settings


@pytest.mark.parametrize(
    ("mode", "expected_chunk_ids"),
    [
        ("vector", [CHUNK_A_ID, CHUNK_B_ID]),
        ("keyword", [CHUNK_B_ID, CHUNK_A_ID]),
        ("hybrid", [CHUNK_A_ID, CHUNK_B_ID]),
        ("hybrid_reranked", [CHUNK_B_ID, CHUNK_A_ID]),
    ],
)
@pytest.mark.asyncio
async def test_search_service_preserves_all_retrieval_modes(
    monkeypatch,
    mode: str,
    expected_chunk_ids: list[uuid.UUID],
) -> None:
    harness = SearchHarness()
    install_search_fakes(monkeypatch, harness)
    request = SemanticSearchRequest(
        query="matching query",
        top_k=2,
        retrieval_mode=mode,
    )

    response = await SearchService(harness.settings).search(
        FakeSession(),
        WORKSPACE_ID,
        request,
    )

    assert [result.chunk_id for result in response.results] == expected_chunk_ids
    assert response.query == "matching query"
    assert response.top_k == 2
    assert response.model_name == "test-embedding"
    assert response.model_revision == "test-revision"
    assert [result.final_rank for result in response.results] == [1, 2]
    assert all(result.retrieval_mode == mode for result in response.results)
    if mode == "keyword":
        assert response.reranker_status is None
        assert response.results[0].similarity_score is None
        assert response.results[0].keyword_rank == 1
        assert not harness.semantic_calls
    elif mode == "vector":
        assert response.results[0].similarity_score == 0.9
        assert response.results[0].semantic_rank == 1
        assert response.reranker_status is None
        assert not harness.keyword_calls
    elif mode == "hybrid":
        assert response.reranker_status is None
        assert response.results[0].rrf_score == pytest.approx(1 / 61 + 1 / 62)
        assert not harness.reranker_calls
    else:
        assert response.reranker_status == "success"
        assert response.results[0].reranker_score == 0.9
        assert harness.reranker_calls == [
            (
                "matching query",
                [
                    f"content for {CHUNK_A_ID}",
                    f"content for {CHUNK_B_ID}",
                ],
            )
        ]


@pytest.mark.asyncio
async def test_search_service_deduplicates_and_applies_workspace_document_filters(
    monkeypatch,
) -> None:
    harness = SearchHarness()
    harness.workspace_document_count = 1
    install_search_fakes(monkeypatch, harness)
    request = SemanticSearchRequest(
        query="matching query",
        document_ids=[DOCUMENT_ID, DOCUMENT_ID],
        retrieval_mode="hybrid",
    )

    await SearchService(harness.settings).search(
        FakeSession(),
        WORKSPACE_ID,
        request,
    )

    expected_filter = [DOCUMENT_ID]
    assert harness.workspace_document_calls == [(WORKSPACE_ID, expected_filter)]
    assert harness.embedding_count_calls == [(WORKSPACE_ID, expected_filter)]
    assert harness.semantic_calls[0][3] == expected_filter
    assert harness.keyword_calls[0][3] == expected_filter


@pytest.mark.parametrize(
    ("session", "document_count", "document_ids", "detail"),
    [
        (
            FakeSession(workspace_exists=False),
            0,
            None,
            "Workspace not found",
        ),
        (
            FakeSession(),
            0,
            [DOCUMENT_ID],
            "One or more documents are not available in this workspace",
        ),
        (
            FakeSession(),
            0,
            None,
            "No documents are available in this workspace",
        ),
    ],
)
@pytest.mark.asyncio
async def test_search_service_preserves_workspace_and_document_404s(
    monkeypatch,
    session: FakeSession,
    document_count: int,
    document_ids: list[uuid.UUID] | None,
    detail: str,
) -> None:
    harness = SearchHarness()
    harness.workspace_document_count = document_count
    install_search_fakes(monkeypatch, harness)
    request = SemanticSearchRequest(
        query="matching query",
        document_ids=document_ids,
    )

    with pytest.raises(HTTPException) as error:
        await SearchService(harness.settings).search(
            session,
            WORKSPACE_ID,
            request,
        )

    assert error.value.status_code == 404
    assert error.value.detail == detail


@pytest.mark.parametrize(
    (
        "any_count",
        "compatible_count",
        "completed_count",
        "expected_detail",
    ),
    [
        (2, 0, 0, "Workspace embeddings do not match the active model configuration"),
        (0, 0, 0, "No completed compatible embeddings are available yet"),
    ],
)
@pytest.mark.asyncio
async def test_search_service_preserves_embedding_configuration_409s(
    monkeypatch,
    any_count: int,
    compatible_count: int,
    completed_count: int,
    expected_detail: str,
) -> None:
    harness = SearchHarness()
    harness.any_embedding_count = any_count
    harness.compatible_embedding_count = compatible_count
    harness.completed_embedding_count = completed_count
    install_search_fakes(monkeypatch, harness)

    with pytest.raises(HTTPException) as error:
        await SearchService(harness.settings).search(
            FakeSession(),
            WORKSPACE_ID,
            SemanticSearchRequest(query="matching query", retrieval_mode="vector"),
        )

    assert error.value.status_code == 409
    assert error.value.detail == expected_detail


@pytest.mark.asyncio
async def test_search_service_preserves_embedding_failure_503(monkeypatch) -> None:
    harness = SearchHarness()
    harness.embedding_error = EmbeddingError("controlled embedding failure")
    install_search_fakes(monkeypatch, harness)

    with pytest.raises(HTTPException) as error:
        await SearchService(harness.settings).search(
            FakeSession(),
            WORKSPACE_ID,
            SemanticSearchRequest(query="matching query", retrieval_mode="vector"),
        )

    assert error.value.status_code == 503
    assert error.value.detail == "The active embedding model is unavailable"


@pytest.mark.asyncio
async def test_search_service_reranker_fallback_disabled_and_not_run(
    monkeypatch,
) -> None:
    harness = SearchHarness()
    harness.reranker_error = search_service_module.RerankerError(
        "controlled reranker failure"
    )
    install_search_fakes(monkeypatch, harness)
    service = SearchService(harness.settings)
    request = SemanticSearchRequest(
        query="matching query",
        retrieval_mode="hybrid_reranked",
        top_k=2,
    )

    fallback = await service.search(FakeSession(), WORKSPACE_ID, request)
    assert fallback.reranker_status == "fallback"
    assert [result.chunk_id for result in fallback.results] == [
        CHUNK_A_ID,
        CHUNK_B_ID,
    ]
    assert all(result.reranker_score is None for result in fallback.results)

    harness.settings.reranker_enabled = False
    disabled = await service.search(FakeSession(), WORKSPACE_ID, request)
    assert disabled.reranker_status == "disabled"
    assert harness.reranker_calls == [
        (
            "matching query",
            [
                f"content for {CHUNK_A_ID}",
                f"content for {CHUNK_B_ID}",
            ],
        )
    ]

    harness.settings.reranker_enabled = True
    harness.keyword_results = []
    harness.semantic_results = []
    not_run = await service.search(FakeSession(), WORKSPACE_ID, request)
    assert not_run.reranker_status == "not_run"
    assert not not_run.results


def test_search_api_contract_is_unchanged(
    client: TestClient,
    monkeypatch,
) -> None:
    settings = Settings(_env_file=None)
    expected_response = SemanticSearchResponse(
        results=[
            SemanticSearchResult(
                document_id=DOCUMENT_ID,
                chunk_id=CHUNK_A_ID,
                filename="source.pdf",
                chunk_index=3,
                content="matched content",
                page_start=2,
                page_end=2,
                char_start=10,
                char_end=25,
                section_path=None,
                similarity_score=0.9,
                model_name="test-embedding",
                model_revision="test-revision",
                keyword_score=0.2,
                semantic_rank=1,
                keyword_rank=2,
                rrf_score=0.03,
                reranker_score=0.8,
                final_rank=1,
                retrieval_mode="hybrid_reranked",
            )
        ],
        query="matching query",
        top_k=1,
        model_name="test-embedding",
        model_revision="test-revision",
        reranker_status="success",
    )
    calls: list[tuple[object, uuid.UUID, SemanticSearchRequest]] = []

    class FakeSearchService:
        def __init__(self, received_settings: Settings) -> None:
            assert received_settings is settings

        async def search(self, session, workspace_id, request):
            calls.append((session, workspace_id, request))
            return expected_response

    async def override_session():
        yield object()

    monkeypatch.setattr(
        "app.api.v1.search.SearchService",
        FakeSearchService,
    )
    client.app.dependency_overrides[get_db_session] = override_session
    client.app.dependency_overrides[get_settings] = lambda: settings
    try:
        response = client.post(
            f"/api/v1/workspaces/{WORKSPACE_ID}/search",
            json={
                "query": "matching query",
                "top_k": 1,
                "retrieval_mode": "hybrid_reranked",
            },
        )
    finally:
        client.app.dependency_overrides.clear()

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {
        "results",
        "query",
        "top_k",
        "model_name",
        "model_revision",
        "reranker_status",
    }
    assert set(payload["results"][0]) == {
        "document_id",
        "chunk_id",
        "filename",
        "chunk_index",
        "content",
        "page_start",
        "page_end",
        "char_start",
        "char_end",
        "section_path",
        "similarity_score",
        "model_name",
        "model_revision",
        "keyword_score",
        "semantic_rank",
        "keyword_rank",
        "rrf_score",
        "reranker_score",
        "final_rank",
        "retrieval_mode",
    }
    assert payload["reranker_status"] == "success"
    assert len(calls) == 1
    assert calls[0][1] == WORKSPACE_ID
    assert calls[0][2].query == "matching query"
    assert calls[0][2].retrieval_mode == "hybrid_reranked"
