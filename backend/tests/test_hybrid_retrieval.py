import asyncio
import uuid

import numpy as np
import pytest
from sqlalchemy import delete, select
from sqlalchemy.pool import NullPool

from app.core.config import get_settings
from app.db.session import AsyncSessionLocal, engine
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.user import User
from app.models.workspace import Workspace
from app.repositories.keyword_search import keyword_search
from app.services.retrieval.reranker import RerankerError, RerankerService, clear_reranker_cache
from app.services.retrieval.rrf import reciprocal_rank_fusion


def run_database_operation(coroutine):
    async def run_and_dispose():
        try:
            return await coroutine
        finally:
            await engine.dispose()

    return asyncio.run(run_and_dispose())


def test_rrf_fusion_formula_duplicate_removal_and_stable_order() -> None:
    chunk_a = uuid.UUID(int=1)
    chunk_b = uuid.UUID(int=2)
    chunk_c = uuid.UUID(int=3)
    semantic = [
        {"chunk_id": chunk_a, "similarity_score": 0.9},
        {"chunk_id": chunk_b, "similarity_score": 0.8},
    ]
    keyword = [
        {"chunk_id": chunk_b, "keyword_score": 0.7},
        {"chunk_id": chunk_a, "keyword_score": 0.6},
        {"chunk_id": chunk_c, "keyword_score": 0.5},
    ]

    fused = reciprocal_rank_fusion(semantic, keyword, k=60, candidate_limit=30)
    assert len(fused) == 3
    assert fused[0].chunk_id in {chunk_a, chunk_b}
    assert fused[0].rrf_score == pytest.approx(1.0 / 61 + 1.0 / 62)
    assert fused[0].semantic_rank is not None
    assert fused[0].keyword_rank is not None
    assert fused[-1].chunk_id == chunk_c
    assert fused[-1].semantic_rank is None

    one_list = reciprocal_rank_fusion(
        [{"chunk_id": chunk_a, "similarity_score": 1.0}],
        [],
        k=60,
    )
    assert len(one_list) == 1
    assert one_list[0].rrf_score == pytest.approx(1.0 / 61)
    assert reciprocal_rank_fusion([], [], k=60) == []

    duplicate = reciprocal_rank_fusion(
        [
            {"chunk_id": chunk_a, "similarity_score": 0.9},
            {"chunk_id": chunk_a, "similarity_score": 0.8},
        ],
        [],
    )
    assert len(duplicate) == 1


def test_reranker_pair_scoring_caching_and_invalid_output(monkeypatch) -> None:
    settings = get_settings()
    clear_reranker_cache()
    service = RerankerService(settings)
    calls: list[list[tuple[str, str]]] = []

    class FakeModel:
        def predict(self, pairs, **kwargs) -> np.ndarray:
            calls.append(pairs)
            assert kwargs["batch_size"] == settings.reranker_batch_size
            assert kwargs["apply_softmax"] is False
            return np.array([0.8, 0.2])

    monkeypatch.setattr(
        RerankerService,
        "model",
        property(lambda _self: FakeModel()),
    )
    scores = service.score_pairs(
        "technical identifier",
        ["Exact identifier ABC-123", "General overview"],
    )
    assert scores == [0.8, 0.2]
    assert calls == [
        [
            ("technical identifier", "Exact identifier ABC-123"),
            ("technical identifier", "General overview"),
        ]
    ]

    class InvalidModel:
        def predict(self, pairs, **kwargs) -> np.ndarray:
            return np.array([np.nan])

    monkeypatch.setattr(
        RerankerService,
        "model",
        property(lambda _self: InvalidModel()),
    )
    with pytest.raises(RerankerError, match="non-finite"):
        service.score_pairs("query", ["passage"])

    clear_reranker_cache()


def test_postgresql_full_text_search_isolates_workspace_and_document_filter(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        engine.sync_engine,
        "pool",
        NullPool(engine.sync_engine.pool._creator),
    )
    user_id = uuid.uuid4()
    workspace_id = uuid.uuid4()
    other_workspace_id = uuid.uuid4()
    document_id = uuid.uuid4()
    other_document_id = uuid.uuid4()

    async def seed() -> None:
        async with AsyncSessionLocal() as session:
            session.add(
                User(
                    id=user_id,
                    email=f"hybrid-search-{user_id}@example.test",
                    display_name="Hybrid search test",
                )
            )
            await session.flush()
            session.add_all(
                [
                    Workspace(
                        id=workspace_id,
                        name="Isolated hybrid workspace",
                        owner_id=user_id,
                    ),
                    Workspace(
                        id=other_workspace_id,
                        name="Other hybrid workspace",
                        owner_id=user_id,
                    ),
                ]
            )
            await session.flush()
            for owner_workspace_id, owner_document_id, filename, content in [
                (
                    workspace_id,
                    document_id,
                    "exact-terms.pdf",
                    "The incident identifier is ABC-123 and the release date is 2027-01-01.",
                ),
                (
                    workspace_id,
                    uuid.uuid4(),
                    "general.pdf",
                    "General product release information.",
                ),
                (
                    other_workspace_id,
                    other_document_id,
                    "cross-workspace.pdf",
                    "ABC-123 is described in the other workspace.",
                ),
            ]:
                document = Document(
                    id=owner_document_id,
                    workspace_id=owner_workspace_id,
                    filename=filename,
                    title=filename,
                    content_hash=uuid.uuid4().hex + uuid.uuid4().hex,
                    storage_key=f"test/{owner_document_id}.pdf",
                    object_key=f"test/{owner_document_id}.pdf",
                    file_size=100,
                    mime_type="application/pdf",
                    processing_status="completed",
                    status="completed",
                )
                session.add(document)
                await session.flush()
                session.add(
                    DocumentChunk(
                        document_id=owner_document_id,
                        workspace_id=owner_workspace_id,
                        chunk_index=0,
                        content=content,
                        token_count=len(content.split()),
                        page_start=1,
                        page_end=1,
                        char_start=0,
                        char_end=len(content),
                        chunking_strategy="integration-test",
                        chunking_version="1",
                    )
                )
            await session.commit()

    run_database_operation(seed())
    try:
        async def search() -> tuple[list[dict], list[dict], list[dict]]:
            async with AsyncSessionLocal() as session:
                exact = await keyword_search(
                    session,
                    workspace_id,
                    "ABC-123 2027-01-01",
                    "english",
                    30,
                )
                filtered = await keyword_search(
                    session,
                    workspace_id,
                    "ABC-123",
                    "english",
                    30,
                    [document_id],
                )
                no_match = await keyword_search(
                    session,
                    workspace_id,
                    "not-present-in-any-document",
                    "english",
                    30,
                )
                return exact, filtered, no_match

        exact, filtered, no_match = run_database_operation(search())
        assert exact
        assert all(result["document_id"] != other_document_id for result in exact)
        assert all(result["filename"] != "cross-workspace.pdf" for result in exact)
        assert len(filtered) == 1
        assert filtered[0]["document_id"] == document_id
        assert no_match == []

        async def stop_word_and_exact_index() -> tuple[list[dict], str]:
            async with AsyncSessionLocal() as session:
                stop_words = await keyword_search(
                    session,
                    workspace_id,
                    "the and",
                    "english",
                    30,
                )
                generated = await session.scalar(
                    select(DocumentChunk.search_vector)
                    .join(Document, Document.id == DocumentChunk.document_id)
                    .where(
                        Document.id == document_id,
                        DocumentChunk.workspace_id == workspace_id,
                    )
                )
                return stop_words, str(generated)

        stop_words, generated = run_database_operation(stop_word_and_exact_index())
        assert stop_words == []
        assert "abc" in generated.lower()
    finally:
        async def cleanup() -> None:
            async with AsyncSessionLocal() as session:
                await session.execute(
                    delete(Workspace).where(
                        Workspace.id.in_([workspace_id, other_workspace_id])
                    )
                )
                await session.execute(delete(User).where(User.id == user_id))
                await session.commit()

        run_database_operation(cleanup())
