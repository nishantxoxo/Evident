import asyncio
import math
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import fitz
import pytest
from fastapi.testclient import TestClient
from redis.exceptions import RedisError
from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import NullPool

from app.api.v1 import documents as documents_api
from app.core.config import get_settings
from app.core.exceptions import EmbeddingError
from app.db.session import AsyncSessionLocal, engine
from app.main import app
from app.models.chunk_embedding import ChunkEmbedding
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.user import User
from app.models.workspace import Workspace
from app.services.embeddings.backfill import backfill_pending_embeddings
from app.services.embeddings.service import get_embedding_identity
from app.services.storage import MinioStorage
from app.workers.celery_app import celery_app


@dataclass(frozen=True)
class SeededDocument:
    user_id: uuid.UUID
    workspace_id: uuid.UUID
    document_id: uuid.UUID
    chunk_ids: list[uuid.UUID]
    embedding_ids: list[uuid.UUID]


def run_database_operation(coroutine):
    async def run_and_dispose():
        try:
            return await coroutine
        finally:
            await engine.dispose()

    return asyncio.run(run_and_dispose())


def isolate_database_pool(monkeypatch) -> None:
    monkeypatch.setattr(
        engine.sync_engine,
        "pool",
        NullPool(engine.sync_engine.pool._creator),
    )


def require_redis() -> None:
    import app.workers.embedding_tasks as embedding_tasks

    try:
        embedding_tasks.redis_client.ping()
    except RedisError as exc:
        pytest.skip(f"Redis integration service is unavailable: {exc}")


async def seed_document(
    contents: list[str],
    *,
    with_embeddings: bool = False,
    embedding_status: str = "pending",
) -> SeededDocument:
    identity = get_embedding_identity(get_settings())
    user_id = uuid.uuid4()
    workspace_id = uuid.uuid4()
    document_id = uuid.uuid4()
    chunk_ids: list[uuid.UUID] = []
    embedding_ids: list[uuid.UUID] = []

    async with AsyncSessionLocal() as session:
        session.add(
            User(
                id=user_id,
                email=f"embedding-reliability-{user_id}@example.test",
                display_name="Embedding reliability integration test",
            )
        )
        await session.flush()
        session.add(
            Workspace(
                id=workspace_id,
                name="Isolated embedding reliability workspace",
                owner_id=user_id,
            )
        )
        await session.flush()
        session.add(
            Document(
                id=document_id,
                workspace_id=workspace_id,
                filename="reliability-test.pdf",
                title="Reliability test document",
                content_hash=uuid.uuid4().hex + uuid.uuid4().hex,
                storage_key=f"test/{document_id}.pdf",
                object_key=f"test/{document_id}.pdf",
                file_size=128,
                mime_type="application/pdf",
                processing_status="completed",
                status="completed",
            )
        )
        await session.flush()

        for index, content in enumerate(contents):
            chunk = DocumentChunk(
                document_id=document_id,
                workspace_id=workspace_id,
                chunk_index=index,
                content=content,
                token_count=len(content.split()),
                page_start=1,
                page_end=1,
                char_start=0,
                char_end=len(content),
                chunking_strategy="integration-test",
                chunking_version="1",
            )
            session.add(chunk)
            await session.flush()
            chunk_ids.append(chunk.id)

            if with_embeddings:
                embedding = ChunkEmbedding(
                    chunk_id=chunk.id,
                    model_name=identity.model_name,
                    model_revision=identity.model_revision,
                    dimensions=identity.dimensions,
                    preprocessing_version=identity.preprocessing_version,
                    normalization_config=identity.normalization_config,
                    status=embedding_status,
                )
                session.add(embedding)
                await session.flush()
                embedding_ids.append(embedding.id)
        await session.commit()

    return SeededDocument(
        user_id,
        workspace_id,
        document_id,
        chunk_ids,
        embedding_ids,
    )


async def cleanup_document(record: SeededDocument) -> None:
    async with AsyncSessionLocal() as session:
        await session.execute(delete(Workspace).where(Workspace.id == record.workspace_id))
        await session.execute(delete(User).where(User.id == record.user_id))
        await session.commit()


def test_embedding_retries_exhaust_persist_failure_and_allow_recovery(monkeypatch) -> None:
    isolate_database_pool(monkeypatch)
    require_redis()
    record = run_database_operation(
        seed_document(
            ["A transient failure should retry.", "A persistent failure should be recorded."],
            with_embeddings=True,
        )
    )

    import app.workers.embedding_tasks as embedding_tasks

    transient_attempts = 0

    def fail_once(_self, texts: list[str]) -> list[list[float]]:
        nonlocal transient_attempts
        transient_attempts += 1
        if transient_attempts == 1:
            raise EmbeddingError("controlled temporary model failure")
        return [[1.0] + [0.0] * 383 for _ in texts]

    monkeypatch.setattr(embedding_tasks.EmbeddingService, "encode_documents", fail_once)
    try:
        transient_result = embedding_tasks.generate_embeddings.apply(
            args=[[str(record.embedding_ids[0])]]
        ).get()
        assert transient_result == {"status": "completed", "completed": 1}
        assert transient_attempts == 2

        persistent_attempts = 0

        def always_fail(_self, _texts: list[str]) -> list[list[float]]:
            nonlocal persistent_attempts
            persistent_attempts += 1
            raise EmbeddingError("controlled persistent model failure")

        monkeypatch.setattr(
            embedding_tasks.EmbeddingService,
            "encode_documents",
            always_fail,
        )
        failed_result = embedding_tasks.generate_embeddings.apply(
            args=[[str(record.embedding_ids[1])]]
        ).get()
        assert failed_result == {"status": "failed", "completed": 0}
        assert persistent_attempts == embedding_tasks.generate_embeddings.max_retries + 1
        assert embedding_tasks.redis_client.exists(
            f"chunk-embedding-lock:{record.embedding_ids[1]}"
        ) == 0

        async def read_failed_row() -> tuple[str, str | None]:
            async with AsyncSessionLocal() as session:
                row = await session.get(ChunkEmbedding, record.embedding_ids[1])
                assert row is not None
                return row.status, row.processing_error

        status, processing_error = run_database_operation(read_failed_row())
        assert status == "failed"
        assert processing_error is not None
        assert "controlled persistent model failure" in processing_error

        monkeypatch.setattr(
            embedding_tasks.EmbeddingService,
            "encode_documents",
            lambda _self, texts: [[1.0] + [0.0] * 383 for _ in texts],
        )
        recovered_result = embedding_tasks.generate_embeddings.apply(
            args=[[str(record.embedding_ids[1])]]
        ).get()
        assert recovered_result == {"status": "completed", "completed": 1}

        async def read_recovered_row() -> tuple[str, str | None, int]:
            async with AsyncSessionLocal() as session:
                row = await session.get(ChunkEmbedding, record.embedding_ids[1])
                assert row is not None
                dimensions = len(row.embedding) if row.embedding is not None else 0
                return row.status, row.processing_error, dimensions

        assert run_database_operation(read_recovered_row()) == ("completed", None, 384)
    finally:
        run_database_operation(cleanup_document(record))


def test_real_redis_lock_serializes_concurrent_workers_and_unique_constraint_guards(
    monkeypatch,
) -> None:
    isolate_database_pool(monkeypatch)
    require_redis()
    record = run_database_operation(
        seed_document(["Two concurrent tasks must not overwrite this vector."], with_embeddings=True)
    )

    import app.workers.embedding_tasks as embedding_tasks

    entered_encoder = threading.Event()
    release_encoder = threading.Event()
    encoder_calls = 0

    def blocking_encoder(_self, texts: list[str]) -> list[list[float]]:
        nonlocal encoder_calls
        encoder_calls += 1
        entered_encoder.set()
        if not release_encoder.wait(timeout=10):
            raise TimeoutError("Test did not release the blocked encoder")
        return [[1.0] + [0.0] * 383 for _ in texts]

    monkeypatch.setattr(
        embedding_tasks.EmbeddingService,
        "encode_documents",
        blocking_encoder,
    )
    lock_key = f"chunk-embedding-lock:{record.embedding_ids[0]}"
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            first = executor.submit(
                lambda: embedding_tasks.generate_embeddings.apply(
                    args=[[str(record.embedding_ids[0])]]
                ).get()
            )
            assert entered_encoder.wait(timeout=10)
            second = embedding_tasks.generate_embeddings.apply(
                args=[[str(record.embedding_ids[0])]]
            ).get()
            release_encoder.set()

            assert first.result(timeout=10) == {"status": "completed", "completed": 1}
        assert second == {"status": "already_processing", "completed": 0}
        assert encoder_calls == 1
        assert embedding_tasks.redis_client.exists(lock_key) == 0

        async def verify_and_test_unique_constraint() -> tuple[str, int, bool]:
            identity = get_embedding_identity(get_settings())
            async with AsyncSessionLocal() as session:
                row = await session.get(ChunkEmbedding, record.embedding_ids[0])
                assert row is not None
                persisted_vector = row.embedding
                result_count = await session.scalar(
                    select(func.count(ChunkEmbedding.id)).where(
                        ChunkEmbedding.chunk_id == record.chunk_ids[0],
                        ChunkEmbedding.model_name == identity.model_name,
                        ChunkEmbedding.model_revision == identity.model_revision,
                        ChunkEmbedding.preprocessing_version
                        == identity.preprocessing_version,
                        ChunkEmbedding.normalization_config
                        == identity.normalization_config,
                    )
                )
                session.add(
                    ChunkEmbedding(
                        chunk_id=record.chunk_ids[0],
                        model_name=identity.model_name,
                        model_revision=identity.model_revision,
                        dimensions=identity.dimensions,
                        preprocessing_version=identity.preprocessing_version,
                        normalization_config=identity.normalization_config,
                        status="pending",
                    )
                )
                try:
                    await session.commit()
                except IntegrityError:
                    await session.rollback()
                    rejected_duplicate = True
                else:
                    rejected_duplicate = False
                return (
                    "completed" if persisted_vector is not None else "missing",
                    result_count or 0,
                    rejected_duplicate,
                )

        assert run_database_operation(verify_and_test_unique_constraint()) == (
            "completed",
            1,
            True,
        )
    finally:
        release_encoder.set()
        run_database_operation(cleanup_document(record))


def test_expired_lock_cannot_commit_stale_result_and_stale_row_is_recoverable(
    monkeypatch,
) -> None:
    isolate_database_pool(monkeypatch)
    require_redis()
    record = run_database_operation(
        seed_document(["An expired worker lock must not permit stale writes."], with_embeddings=True)
    )

    import app.workers.embedding_tasks as embedding_tasks

    entered_encoder = threading.Event()
    release_encoder = threading.Event()

    def blocking_encoder(_self, texts: list[str]) -> list[list[float]]:
        entered_encoder.set()
        if not release_encoder.wait(timeout=10):
            raise TimeoutError("Test did not release the expired-lock worker")
        return [[1.0] + [0.0] * 383 for _ in texts]

    original_lock = embedding_tasks.redis_client.lock

    def short_redis_lock(name: str, **kwargs):
        return original_lock(
            name,
            timeout=0.25,
            blocking_timeout=kwargs.get("blocking_timeout", 0),
        )

    monkeypatch.setattr(embedding_tasks.redis_client, "lock", short_redis_lock)
    monkeypatch.setattr(
        embedding_tasks.EmbeddingService,
        "encode_documents",
        blocking_encoder,
    )
    lock_key = f"chunk-embedding-lock:{record.embedding_ids[0]}"
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            first = executor.submit(
                lambda: embedding_tasks.generate_embeddings.apply(
                    args=[[str(record.embedding_ids[0])]]
                ).get()
            )
            assert entered_encoder.wait(timeout=10)
            time.sleep(0.4)
            assert embedding_tasks.redis_client.exists(lock_key) == 0

            after_expiry = embedding_tasks.generate_embeddings.apply(
                args=[[str(record.embedding_ids[0])]]
            ).get()
            assert after_expiry == {"status": "nothing_pending", "completed": 0}
            release_encoder.set()
            assert first.result(timeout=10) == {"status": "lock_lost", "completed": 0}

        async def mark_stale() -> str:
            async with AsyncSessionLocal() as session:
                await session.execute(
                    update(ChunkEmbedding)
                    .where(ChunkEmbedding.id == record.embedding_ids[0])
                    .values(
                        updated_at=datetime.now(timezone.utc) - timedelta(hours=1)
                    )
                )
                await session.commit()
                row = await session.get(ChunkEmbedding, record.embedding_ids[0])
                assert row is not None
                return row.status

        assert run_database_operation(mark_stale()) == "processing"
        dispatched: list[list[str]] = []
        monkeypatch.setattr(
            celery_app,
            "send_task",
            lambda _name, args, **_kwargs: dispatched.append(args[0]),
        )
        assert (
            run_database_operation(
                backfill_pending_embeddings(document_id=record.document_id)
            )
            == 1
        )
        assert dispatched == [[str(record.embedding_ids[0])]]

        monkeypatch.setattr(
            embedding_tasks.EmbeddingService,
            "encode_documents",
            lambda _self, texts: [[0.0, 1.0] + [0.0] * 382 for _ in texts],
        )
        recovered = embedding_tasks.generate_embeddings.apply(
            args=[dispatched[0]]
        ).get()
        assert recovered == {"status": "completed", "completed": 1}
        assert embedding_tasks.redis_client.exists(lock_key) == 0
    finally:
        release_encoder.set()
        run_database_operation(cleanup_document(record))


def test_ingestion_enqueue_failure_is_recovered_by_document_scoped_backfill(
    monkeypatch,
) -> None:
    isolate_database_pool(monkeypatch)
    require_redis()

    async def create_workspace() -> tuple[uuid.UUID, uuid.UUID]:
        user_id = uuid.uuid4()
        workspace_id = uuid.uuid4()
        async with AsyncSessionLocal() as session:
            session.add(
                User(
                    id=user_id,
                    email=f"embedding-enqueue-failure-{user_id}@example.test",
                    display_name="Embedding enqueue failure integration test",
                )
            )
            await session.flush()
            session.add(
                Workspace(
                    id=workspace_id,
                    name="Isolated enqueue failure workspace",
                    owner_id=user_id,
                )
            )
            await session.commit()
            return user_id, workspace_id

    user_id, workspace_id = run_database_operation(create_workspace())
    storage = MinioStorage(documents_api.get_settings())
    uploaded_document_id: uuid.UUID | None = None
    ingestion_scheduled: list[str] = []
    embedding_enqueue_attempts: list[list[str]] = []

    def fail_embedding_enqueue(task_name: str, args: list[str], **_kwargs) -> None:
        if task_name == "app.workers.tasks.ingest_document":
            ingestion_scheduled.append(task_name)
            return
        assert task_name == "app.workers.embedding_tasks.generate_embeddings"
        embedding_enqueue_attempts.append(args[0])
        raise RuntimeError("Controlled Celery broker outage")

    monkeypatch.setattr(celery_app, "send_task", fail_embedding_enqueue)
    app.dependency_overrides[documents_api.get_storage] = lambda: storage

    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text(
        (72, 72),
        "A committed PDF chunk remains available after embedding enqueue failure.",
    )
    pdf_bytes = pdf.tobytes()
    pdf.close()

    try:
        with TestClient(app) as client:
            upload_response = client.post(
                f"/api/v1/workspaces/{workspace_id}/documents",
                files={"file": ("enqueue-recovery.pdf", pdf_bytes, "application/pdf")},
            )
            assert upload_response.status_code == 200, upload_response.text
            uploaded_document_id = uuid.UUID(upload_response.json()["id"])
            assert ingestion_scheduled == ["app.workers.tasks.ingest_document"]

            from app.workers.tasks import ingest_document

            ingest_result = ingest_document.apply(
                args=[str(uploaded_document_id), str(workspace_id)]
            ).get()
            assert ingest_result["status"] == "completed"
            assert len(embedding_enqueue_attempts) == 1

            async def read_ingestion_output() -> tuple[int, int, int]:
                async with AsyncSessionLocal() as session:
                    chunk_count = await session.scalar(
                        select(func.count(DocumentChunk.id)).where(
                            DocumentChunk.document_id == uploaded_document_id
                        )
                    )
                    pending_count = await session.scalar(
                        select(func.count(ChunkEmbedding.id))
                        .join(
                            DocumentChunk,
                            DocumentChunk.id == ChunkEmbedding.chunk_id,
                        )
                        .where(
                            DocumentChunk.document_id == uploaded_document_id,
                            ChunkEmbedding.status == "pending",
                        )
                    )
                    completed_count = await session.scalar(
                        select(func.count(ChunkEmbedding.id))
                        .join(
                            DocumentChunk,
                            DocumentChunk.id == ChunkEmbedding.chunk_id,
                        )
                        .where(
                            DocumentChunk.document_id == uploaded_document_id,
                            ChunkEmbedding.status == "completed",
                        )
                    )
                    return chunk_count or 0, pending_count or 0, completed_count or 0

            chunk_count, pending_count, completed_count = run_database_operation(
                read_ingestion_output()
            )
            assert chunk_count > 0
            assert pending_count == chunk_count
            assert completed_count == 0

            scheduled_groups: list[list[str]] = []
            monkeypatch.setattr(
                celery_app,
                "send_task",
                lambda task_name, args, **_kwargs: (
                    scheduled_groups.append(args[0])
                    if task_name == "app.workers.embedding_tasks.generate_embeddings"
                    else None
                ),
            )
            first_backfill_count = run_database_operation(
                backfill_pending_embeddings(document_id=uploaded_document_id)
            )
            second_backfill_count = run_database_operation(
                backfill_pending_embeddings(document_id=uploaded_document_id)
            )
            assert first_backfill_count == chunk_count
            assert second_backfill_count == chunk_count
            assert len(scheduled_groups) == 2

            import app.workers.embedding_tasks as embedding_tasks

            monkeypatch.setattr(
                embedding_tasks.EmbeddingService,
                "encode_documents",
                lambda _self, texts: [[1.0] + [0.0] * 383 for _ in texts],
            )
            for group in scheduled_groups:
                embedding_tasks.generate_embeddings.apply(args=[group]).get()

            async def verify_recovery() -> tuple[int, int, int, int]:
                identity = get_embedding_identity(get_settings())
                async with AsyncSessionLocal() as session:
                    row_count = await session.scalar(
                        select(func.count(ChunkEmbedding.id))
                        .join(
                            DocumentChunk,
                            DocumentChunk.id == ChunkEmbedding.chunk_id,
                        )
                        .where(DocumentChunk.document_id == uploaded_document_id)
                    )
                    completed = await session.scalar(
                        select(func.count(ChunkEmbedding.id))
                        .join(
                            DocumentChunk,
                            DocumentChunk.id == ChunkEmbedding.chunk_id,
                        )
                        .where(
                            DocumentChunk.document_id == uploaded_document_id,
                            ChunkEmbedding.status == "completed",
                        )
                    )
                    unique_chunks = await session.scalar(
                        select(func.count(func.distinct(ChunkEmbedding.chunk_id)))
                        .join(
                            DocumentChunk,
                            DocumentChunk.id == ChunkEmbedding.chunk_id,
                        )
                        .where(
                            DocumentChunk.document_id == uploaded_document_id,
                            ChunkEmbedding.model_name == identity.model_name,
                            ChunkEmbedding.model_revision == identity.model_revision,
                        )
                    )
                    return (
                        row_count or 0,
                        completed or 0,
                        unique_chunks or 0,
                        await session.scalar(
                            select(func.count(ChunkEmbedding.id))
                            .join(
                                DocumentChunk,
                                DocumentChunk.id == ChunkEmbedding.chunk_id,
                            )
                            .where(
                                DocumentChunk.document_id == uploaded_document_id,
                                ChunkEmbedding.status == "processing",
                            )
                        )
                        or 0,
                    )

            row_count, completed, unique_chunks, processing = run_database_operation(
                verify_recovery()
            )
            assert row_count == chunk_count
            assert completed == chunk_count
            assert unique_chunks == chunk_count
            assert processing == 0
    finally:
        app.dependency_overrides.pop(documents_api.get_storage, None)
        if uploaded_document_id is not None:
            with TestClient(app) as cleanup_client:
                cleanup_client.delete(f"/api/v1/documents/{uploaded_document_id}")

        async def cleanup_workspace() -> None:
            async with AsyncSessionLocal() as session:
                await session.execute(delete(Workspace).where(Workspace.id == workspace_id))
                await session.execute(delete(User).where(User.id == user_id))
                await session.commit()

        run_database_operation(cleanup_workspace())


def test_real_model_backfills_existing_document_without_embedding_rows(monkeypatch) -> None:
    isolate_database_pool(monkeypatch)
    require_redis()
    record = run_database_operation(
        seed_document(
            [
                "Legacy chunks can be found by a document-scoped backfill.",
                "The backfill writes vectors without changing their source chunks.",
            ]
        )
    )
    identity = get_embedding_identity(get_settings())

    async def capture_source_records() -> tuple[tuple, tuple]:
        async with AsyncSessionLocal() as session:
            document = await session.get(Document, record.document_id)
            assert document is not None
            document_state = (
                document.title,
                document.status,
                document.processing_status,
                document.updated_at,
            )
            chunks = await session.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == record.document_id)
                .order_by(DocumentChunk.chunk_index)
            )
            chunk_state = tuple(
                (
                    chunk.id,
                    chunk.chunk_index,
                    chunk.content,
                    chunk.token_count,
                    chunk.page_start,
                    chunk.page_end,
                    chunk.char_start,
                    chunk.char_end,
                    chunk.updated_at,
                )
                for chunk in chunks.all()
            )
            return document_state, chunk_state

    source_state = run_database_operation(capture_source_records())
    scheduled_groups: list[list[str]] = []
    monkeypatch.setattr(
        celery_app,
        "send_task",
        lambda task_name, args, **_kwargs: (
            scheduled_groups.append(args[0])
            if task_name == "app.workers.embedding_tasks.generate_embeddings"
            else None
        ),
    )

    try:
        dispatched = run_database_operation(
            backfill_pending_embeddings(document_id=record.document_id)
        )
        assert dispatched == len(record.chunk_ids)
        assert len(scheduled_groups) == 1

        async def verify_pending_rows() -> tuple[int, int]:
            async with AsyncSessionLocal() as session:
                result = await session.scalars(
                    select(ChunkEmbedding).where(
                        ChunkEmbedding.chunk_id.in_(record.chunk_ids),
                        ChunkEmbedding.model_name == identity.model_name,
                        ChunkEmbedding.model_revision == identity.model_revision,
                        ChunkEmbedding.preprocessing_version
                        == identity.preprocessing_version,
                        ChunkEmbedding.normalization_config
                        == identity.normalization_config,
                    )
                )
                rows = result.all()
                return len(rows), sum(row.status == "pending" for row in rows)

        assert run_database_operation(verify_pending_rows()) == (
            len(record.chunk_ids),
            len(record.chunk_ids),
        )

        import app.workers.embedding_tasks as embedding_tasks

        result = embedding_tasks.generate_embeddings.apply(
            args=[scheduled_groups[0]]
        ).get()
        assert result == {"status": "completed", "completed": len(record.chunk_ids)}

        async def verify_real_vectors() -> tuple[int, int, float, tuple, tuple, bool]:
            async with AsyncSessionLocal() as session:
                rows = await session.scalars(
                    select(ChunkEmbedding)
                    .where(ChunkEmbedding.chunk_id.in_(record.chunk_ids))
                    .order_by(ChunkEmbedding.chunk_id)
                )
                embedding_rows = rows.all()
                dimensions = {len(row.embedding) for row in embedding_rows}
                norms = [
                    math.sqrt(sum(float(value) ** 2 for value in row.embedding))
                    for row in embedding_rows
                ]
                document = await session.get(Document, record.document_id)
                assert document is not None
                document_state = (
                    document.title,
                    document.status,
                    document.processing_status,
                    document.updated_at,
                )
                chunks = await session.scalars(
                    select(DocumentChunk)
                    .where(DocumentChunk.document_id == record.document_id)
                    .order_by(DocumentChunk.chunk_index)
                )
                chunk_state = tuple(
                    (
                        chunk.id,
                        chunk.chunk_index,
                        chunk.content,
                        chunk.token_count,
                        chunk.page_start,
                        chunk.page_end,
                        chunk.char_start,
                        chunk.char_end,
                        chunk.updated_at,
                    )
                    for chunk in chunks.all()
                )
                completed = sum(row.status == "completed" for row in embedding_rows)
                compatible_identity = all(
                    row.model_name == identity.model_name
                    and row.model_revision == identity.model_revision
                    and row.dimensions == identity.dimensions
                    and row.preprocessing_version == identity.preprocessing_version
                    and row.normalization_config == identity.normalization_config
                    for row in embedding_rows
                )
                return (
                    len(embedding_rows),
                    completed,
                    min(norms),
                    document_state,
                    chunk_state,
                    compatible_identity and dimensions == {identity.dimensions}
                )

        (
            row_count,
            completed_count,
            minimum_norm,
            after_document_state,
            after_chunk_state,
            compatible_identity,
        ) = run_database_operation(verify_real_vectors())
        assert row_count == len(record.chunk_ids)
        assert completed_count == len(record.chunk_ids)
        assert minimum_norm == pytest.approx(1.0, abs=1e-4)
        assert compatible_identity
        assert (after_document_state, after_chunk_state) == source_state

        assert (
            run_database_operation(
                backfill_pending_embeddings(document_id=record.document_id)
            )
            == 0
        )
        assert len(scheduled_groups) == 1
        assert run_database_operation(verify_pending_rows()) == (
            len(record.chunk_ids),
            0,
        )
    finally:
        run_database_operation(cleanup_document(record))
