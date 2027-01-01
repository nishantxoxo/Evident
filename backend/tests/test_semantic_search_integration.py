import asyncio
import uuid

import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select
from sqlalchemy.pool import NullPool

from app.core.config import get_settings
from app.db.session import AsyncSessionLocal, engine
from app.main import app
from app.models.chunk_embedding import ChunkEmbedding
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.user import User
from app.models.workspace import Workspace
from app.services.embeddings.service import EmbeddingService, get_embedding_identity
from app.services.retrieval.reranker import RerankerError, RerankerService


def run_database_operation(coroutine):
    async def run_and_dispose():
        try:
            return await coroutine
        finally:
            await engine.dispose()

    return asyncio.run(run_and_dispose())


def test_search_filters_incompatible_embeddings_and_worker_is_idempotent(monkeypatch) -> None:
    monkeypatch.setattr(
        engine.sync_engine,
        "pool",
        NullPool(engine.sync_engine.pool._creator),
    )
    settings = get_settings()
    identity = get_embedding_identity(settings)
    user_id = uuid.uuid4()
    workspace_id = uuid.uuid4()
    other_workspace_id = uuid.uuid4()
    entries: dict[str, tuple[uuid.UUID, uuid.UUID, uuid.UUID | None]] = {}

    async def seed_database() -> None:
        async with AsyncSessionLocal() as session:
            user = User(
                id=user_id,
                email=f"semantic-search-{user_id}@example.test",
                display_name="Semantic search integration test",
            )
            session.add(user)
            await session.flush()
            workspace = Workspace(
                id=workspace_id,
                name="Semantic search isolated workspace",
                owner_id=user_id,
            )
            other_workspace = Workspace(
                id=other_workspace_id,
                name="Semantic search other workspace",
                owner_id=user_id,
            )
            session.add_all([workspace, other_workspace])
            await session.flush()

            definitions = [
                ("closest", workspace_id, "Closest matching passage", [1.0] + [0.0] * 383, "completed", identity.model_revision, identity.preprocessing_version),
                ("second", workspace_id, "Second matching passage", [0.9, float(np.sqrt(0.19))] + [0.0] * 382, "completed", identity.model_revision, identity.preprocessing_version),
                ("wrong_revision", workspace_id, "Wrong revision passage", [1.0] + [0.0] * 383, "completed", "0" * 40, identity.preprocessing_version),
                ("wrong_preprocessing", workspace_id, "Wrong preprocessing passage", [1.0] + [0.0] * 383, "completed", identity.model_revision, "different-preprocessor"),
                ("failed", workspace_id, "Failed passage", [1.0] + [0.0] * 383, "failed", identity.model_revision, identity.preprocessing_version),
                ("pending", workspace_id, "Pending passage", None, "pending", identity.model_revision, identity.preprocessing_version),
                ("other_workspace", other_workspace_id, "Cross workspace passage", [1.0] + [0.0] * 383, "completed", identity.model_revision, identity.preprocessing_version),
            ]

            for name, owner_workspace_id, text, vector, status, revision, preprocessing in definitions:
                document_id = uuid.uuid4()
                chunk_id = uuid.uuid4()
                document = Document(
                    id=document_id,
                    workspace_id=owner_workspace_id,
                    filename=f"{name}.pdf",
                    title=name,
                    content_hash=uuid.uuid4().hex + uuid.uuid4().hex[:32],
                    storage_key=f"test/{document_id}.pdf",
                    object_key=f"test/{document_id}.pdf",
                    file_size=100,
                    mime_type="application/pdf",
                    processing_status="completed",
                    status="completed",
                )
                session.add(document)
                await session.flush()
                chunk = DocumentChunk(
                    id=chunk_id,
                    document_id=document_id,
                    workspace_id=owner_workspace_id,
                    chunk_index=0,
                    content=text,
                    token_count=4,
                    page_start=1,
                    page_end=1,
                    char_start=0,
                    char_end=len(text),
                    chunking_strategy="fixed",
                    chunking_version="1",
                )
                session.add(chunk)
                embedding_id = None
                if name != "other_workspace":
                    embedding_id = uuid.uuid4()
                    session.add(
                        ChunkEmbedding(
                            id=embedding_id,
                            chunk_id=chunk_id,
                            model_name=identity.model_name,
                            model_revision=revision,
                            dimensions=identity.dimensions,
                            preprocessing_version=preprocessing,
                            normalization_config=identity.normalization_config,
                            embedding=vector,
                            status=status,
                            processing_error="controlled failed embedding" if status == "failed" else None,
                        )
                    )
                else:
                    session.add(
                        ChunkEmbedding(
                            id=uuid.uuid4(),
                            chunk_id=chunk_id,
                            model_name=identity.model_name,
                            model_revision=identity.model_revision,
                            dimensions=identity.dimensions,
                            preprocessing_version=identity.preprocessing_version,
                            normalization_config=identity.normalization_config,
                            embedding=vector,
                            status=status,
                        )
                    )
                entries[name] = (document_id, chunk_id, embedding_id)
            await session.commit()

    run_database_operation(seed_database())

    try:
        import app.workers.embedding_tasks as embedding_tasks

        class FakeLock:
            def acquire(self, blocking: bool = False) -> bool:
                return True

            def release(self) -> None:
                return None

            def owned(self) -> bool:
                return True

        monkeypatch.setattr(
            embedding_tasks.redis_client,
            "lock",
            lambda *args, **kwargs: FakeLock(),
        )
        monkeypatch.setattr(
            embedding_tasks.EmbeddingService,
            "encode_documents",
            lambda self, texts: [[1.0] + [0.0] * 383 for _ in texts],
        )
        monkeypatch.setattr(
            EmbeddingService,
            "encode_query",
            lambda _self, _query: [1.0] + [0.0] * 383,
        )

        with TestClient(app) as client:
            response = client.post(
                f"/api/v1/workspaces/{workspace_id}/search",
                json={"query": "matching passage", "top_k": 10},
            )
            assert response.status_code == 200, response.text
            results = response.json()["results"]
            result_docs = {result["document_id"] for result in results}
            assert result_docs == {
                str(entries["closest"][0]),
                str(entries["second"][0]),
            }
            assert results[0]["document_id"] == str(entries["closest"][0])
            assert results[0]["similarity_score"] == 1.0
            assert all(
                result["model_revision"] == identity.model_revision
                for result in results
            )

            def fail_reranking(_self, _query: str, _passages: list[str]) -> list[float]:
                raise RerankerError("controlled cross-encoder inference failure")

            monkeypatch.setattr(RerankerService, "score_pairs", fail_reranking)
            fallback_response = client.post(
                f"/api/v1/workspaces/{workspace_id}/search",
                json={
                    "query": "matching passage",
                    "top_k": 10,
                    "retrieval_mode": "hybrid_reranked",
                },
            )
            assert fallback_response.status_code == 200, fallback_response.text
            fallback_payload = fallback_response.json()
            fallback_results = fallback_payload["results"]
            assert fallback_payload["reranker_status"] == "fallback"
            assert len(fallback_results) == 2
            assert all(
                result["reranker_score"] is None for result in fallback_results
            )
            expected_fallback = sorted(
                fallback_results,
                key=lambda result: (
                    -(
                        (
                            1.0 / (60 + result["semantic_rank"])
                            if result["semantic_rank"] is not None
                            else 0.0
                        )
                        + (
                            1.0 / (60 + result["keyword_rank"])
                            if result["keyword_rank"] is not None
                            else 0.0
                        )
                    ),
                    result["semantic_rank"] or 10**9,
                    result["keyword_rank"] or 10**9,
                    result["chunk_id"],
                ),
            )
            assert [result["chunk_id"] for result in fallback_results] == [
                result["chunk_id"] for result in expected_fallback
            ]

            monkeypatch.setattr(
                RerankerService,
                "score_pairs",
                lambda _self, _query, passages: [
                    float(index) for index in range(len(passages))
                ],
            )
            success_response = client.post(
                f"/api/v1/workspaces/{workspace_id}/search",
                json={
                    "query": "matching passage",
                    "top_k": 10,
                    "retrieval_mode": "hybrid_reranked",
                },
            )
            assert success_response.status_code == 200, success_response.text
            success_payload = success_response.json()
            assert success_payload["reranker_status"] == "success"
            assert all(
                isinstance(result["reranker_score"], (int, float))
                for result in success_payload["results"]
            )
            assert [
                result["chunk_id"] for result in success_payload["results"]
            ] == [
                result["chunk_id"] for result in reversed(fallback_results)
            ]

            filtered = client.post(
                f"/api/v1/workspaces/{workspace_id}/search",
                json={
                    "query": "matching passage",
                    "top_k": 1,
                    "document_ids": [str(entries["second"][0])],
                },
            )
            assert filtered.status_code == 200
            assert [item["document_id"] for item in filtered.json()["results"]] == [
                str(entries["second"][0])
            ]

            invalid_filter = client.post(
                f"/api/v1/workspaces/{workspace_id}/search",
                json={
                    "query": "matching passage",
                    "document_ids": [str(entries["other_workspace"][0])],
                },
            )
            assert invalid_filter.status_code == 404

            status_response = client.get(
                f"/api/v1/documents/{entries['pending'][0]}/embeddings/status"
            )
            assert status_response.status_code == 200
            assert status_response.json()["pending_embeddings"] == 1

        pending_embedding_id = entries["pending"][2]
        assert pending_embedding_id is not None
        task_result = embedding_tasks.generate_embeddings.apply(
            args=[[str(pending_embedding_id)]]
        ).get()
        assert task_result == {"status": "completed", "completed": 1}

        repeated_result = embedding_tasks.generate_embeddings.apply(
            args=[[str(pending_embedding_id)]]
        ).get()
        assert repeated_result == {"status": "nothing_pending", "completed": 0}

        async def verify_worker_output() -> tuple[int, int, str]:
            async with AsyncSessionLocal() as session:
                row = await session.get(ChunkEmbedding, pending_embedding_id)
                assert row is not None
                count = await session.scalar(
                    select(func.count(ChunkEmbedding.id)).where(
                        ChunkEmbedding.chunk_id == entries["pending"][1],
                        ChunkEmbedding.model_name == identity.model_name,
                        ChunkEmbedding.model_revision == identity.model_revision,
                        ChunkEmbedding.preprocessing_version == identity.preprocessing_version,
                        ChunkEmbedding.normalization_config == identity.normalization_config,
                    )
                )
                dimensions = len(row.embedding) if row.embedding is not None else 0
                return dimensions, count or 0, row.status

        assert run_database_operation(verify_worker_output()) == (384, 1, "completed")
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
