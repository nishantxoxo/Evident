import asyncio
import os
import tempfile
import time
import uuid
from datetime import datetime, timezone

from redis import Redis
from sqlalchemy import delete, select
from sqlalchemy.exc import SQLAlchemyError
import structlog

from app.core.config import get_settings
from app.core.exceptions import (
    ParsingError,
    PermanentParsingError,
    StorageError,
    TransientProcessingError,
)
from app.db.session import AsyncSessionLocal, engine
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.chunk_embedding import ChunkEmbedding
from app.services.embeddings.service import get_embedding_identity
from app.services.ingestion.chunking import create_chunking_strategy
from app.services.ingestion.parser import PyMuPdfParser
from app.services.storage import MinioStorage
from app.workers.celery_app import celery_app


settings = get_settings()
redis_client = Redis.from_url(settings.redis_url)
logger = structlog.get_logger("evident.ingestion")


async def _run_async_with_cleanup(awaitable):
    try:
        return await awaitable
    finally:
        await engine.dispose()


def run_async(awaitable):
    return asyncio.run(_run_async_with_cleanup(awaitable))


async def _mark_terminal_failure(
    document_id: uuid.UUID,
    workspace_id: uuid.UUID,
    error: str,
) -> None:
    async with AsyncSessionLocal() as session:
        document = await session.get(Document, document_id)
        if document is not None:
            document.processing_status = "failed"
            document.status = "failed"
            document.processing_error = error[:4000]
            document.processed_at = datetime.now(timezone.utc)
            await session.commit()


async def _process_document(document_id: uuid.UUID, workspace_id: uuid.UUID) -> None:
    async with AsyncSessionLocal() as session:
        document = await session.scalar(
            select(Document).where(
                Document.id == document_id,
                Document.workspace_id == workspace_id,
            )
        )
        if document is None:
            return
        if document.processing_status not in {
            "uploaded",
            "queued",
            "processing",
            "failed",
        }:
            return

        document.processing_status = "processing"
        document.status = "processing"
        document.processing_error = None
        await session.commit()
        document_id = document.id

    storage = MinioStorage(settings)
    pdf_bytes = storage.download(document.storage_key)
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_file:
            temp_file.write(pdf_bytes)
            temp_path = temp_file.name

        started = time.perf_counter()
        parsed = await asyncio.to_thread(PyMuPdfParser().parse, pdf_bytes)
        chunks = await asyncio.to_thread(
            create_chunking_strategy(settings).chunk,
            parsed.pages,
        )

        async with AsyncSessionLocal() as session:
            document = await session.get(Document, document_id)
            if document is None:
                return

            await session.execute(
                delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
            persisted_chunks: list[DocumentChunk] = []
            for chunk in chunks:
                persisted_chunk = DocumentChunk(
                    document_id=document_id,
                    workspace_id=workspace_id,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    token_count=chunk.token_count,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    section_path=chunk.section_path,
                    bounding_boxes=chunk.bounding_boxes,
                    chunking_strategy=chunk.chunking_strategy,
                    chunking_version=chunk.chunking_version,
                )
                session.add(persisted_chunk)
                persisted_chunks.append(persisted_chunk)
            await session.flush()

            identity = get_embedding_identity(settings)
            pending_embeddings = [
                ChunkEmbedding(
                    chunk_id=persisted_chunk.id,
                    model_name=identity.model_name,
                    model_revision=identity.model_revision,
                    dimensions=identity.dimensions,
                    preprocessing_version=identity.preprocessing_version,
                    normalization_config=identity.normalization_config,
                    status="pending",
                )
                for persisted_chunk in persisted_chunks
            ]
            session.add_all(pending_embeddings)
            await session.flush()
            embedding_ids = [str(embedding.id) for embedding in pending_embeddings]

            document.title = parsed.title or document.filename
            document.page_count = parsed.page_count
            document.processing_status = "requires_ocr" if parsed.requires_ocr else "completed"
            document.status = document.processing_status
            document.processing_error = (
                "No extractable text was found; OCR is required."
                if parsed.requires_ocr
                else None
            )
            document.processed_at = datetime.now(timezone.utc)
            await session.commit()

        for offset in range(0, len(embedding_ids), settings.embedding_batch_size):
            batch_ids = embedding_ids[offset : offset + settings.embedding_batch_size]
            try:
                celery_app.send_task(
                    "app.workers.embedding_tasks.generate_embeddings",
                    args=[batch_ids],
                )
            except Exception:
                logger.exception(
                    "embedding_task_enqueue_failed",
                    document_id=str(document_id),
                    workspace_id=str(workspace_id),
                    pending_embedding_count=len(embedding_ids),
                )

        logger.info(
            "evident_ingestion_completed",
            document_id=str(document_id),
            workspace_id=str(workspace_id),
            stage="completed",
            page_count=parsed.page_count,
            chunk_count=len(chunks),
            duration_ms=int((time.perf_counter() - started) * 1000),
            chunking_strategy=settings.chunking_strategy,
        )
    finally:
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass


@celery_app.task(
    bind=True,
    name="app.workers.tasks.ingest_document",
    autoretry_for=(TransientProcessingError, StorageError),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
)
def ingest_document(self, document_id: str, workspace_id: str) -> dict:
    document_uuid = uuid.UUID(document_id)
    workspace_uuid = uuid.UUID(workspace_id)
    lock = redis_client.lock(
        f"document-processing-lock:{document_uuid}",
        timeout=1800,
        blocking_timeout=0,
    )
    if not lock.acquire(blocking=False):
        return {"status": "already_processing", "document_id": document_id}

    try:
        try:
            run_async(_process_document(document_uuid, workspace_uuid))
            return {"status": "completed", "document_id": document_id}
        except PermanentParsingError as exc:
            run_async(
                _mark_terminal_failure(
                    document_uuid,
                    workspace_uuid,
                    f"Permanent parsing error: {exc}",
                )
            )
            return {"status": "failed", "document_id": document_id}
        except ParsingError as exc:
            run_async(
                _mark_terminal_failure(
                    document_uuid,
                    workspace_uuid,
                    f"Parsing error: {exc}",
                )
            )
            return {"status": "failed", "document_id": document_id}
        except (StorageError, TransientProcessingError) as exc:
            if self.request.retries >= self.max_retries:
                run_async(
                    _mark_terminal_failure(
                        document_uuid,
                        workspace_uuid,
                        f"Processing retry limit reached: {exc}",
                    )
                )
                return {"status": "failed", "document_id": document_id}
            raise self.retry(
                exc=exc,
                countdown=min(300, 2 ** self.request.retries),
            )
        except SQLAlchemyError as exc:
            if self.request.retries >= self.max_retries:
                run_async(
                    _mark_terminal_failure(
                        document_uuid,
                        workspace_uuid,
                        f"Database retry limit reached: {exc.__class__.__name__}",
                    )
                )
                return {"status": "failed", "document_id": document_id}
            raise self.retry(
                exc=TransientProcessingError("Database operation failed"),
                countdown=min(300, 2 ** self.request.retries),
            )
        except Exception as exc:
            run_async(
                _mark_terminal_failure(
                    document_uuid,
                    workspace_uuid,
                    f"Unexpected processing error: {exc.__class__.__name__}",
                )
            )
            return {"status": "failed", "document_id": document_id}
    finally:
        try:
            lock.release()
        except Exception:
            pass
