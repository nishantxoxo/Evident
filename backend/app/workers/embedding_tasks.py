import asyncio
import uuid

import structlog
from redis import Redis
from redis.exceptions import LockError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from app.core.exceptions import EmbeddingError
from app.db.session import AsyncSessionLocal, engine
from app.models.chunk_embedding import ChunkEmbedding
from app.models.document_chunk import DocumentChunk
from app.services.embeddings.constants import EMBEDDING_LOCK_TIMEOUT_SECONDS
from app.services.embeddings.service import EmbeddingService, get_embedding_identity
from app.workers.celery_app import celery_app


settings = get_settings()
redis_client = Redis.from_url(settings.redis_url)
logger = structlog.get_logger("evident.embeddings")


async def _run_and_dispose(awaitable):
    try:
        return await awaitable
    finally:
        await engine.dispose()


def _run_async(awaitable):
    return asyncio.run(_run_and_dispose(awaitable))


async def _reserve_embeddings(
    embedding_ids: list[uuid.UUID],
    allow_processing: bool = False,
) -> list[tuple[uuid.UUID, str]]:
    identity = get_embedding_identity(settings)
    eligible_statuses = ["pending", "failed"]
    if allow_processing:
        eligible_statuses.append("processing")
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(ChunkEmbedding, DocumentChunk.content)
            .join(DocumentChunk, DocumentChunk.id == ChunkEmbedding.chunk_id)
            .where(
                ChunkEmbedding.id.in_(embedding_ids),
                ChunkEmbedding.model_name == identity.model_name,
                ChunkEmbedding.model_revision == identity.model_revision,
                ChunkEmbedding.dimensions == identity.dimensions,
                ChunkEmbedding.preprocessing_version == identity.preprocessing_version,
                ChunkEmbedding.normalization_config == identity.normalization_config,
                ChunkEmbedding.status.in_(eligible_statuses),
            )
            .with_for_update(skip_locked=True)
        )
        reserved: list[tuple[uuid.UUID, str]] = []
        for embedding, content in result.all():
            embedding.status = "processing"
            embedding.processing_error = None
            reserved.append((embedding.id, content))
        await session.commit()
        return reserved


async def _save_embeddings(
    records: list[tuple[uuid.UUID, list[float]]],
) -> None:
    async with AsyncSessionLocal() as session:
        for embedding_id, vector in records:
            embedding = await session.get(ChunkEmbedding, embedding_id)
            if embedding is None or embedding.status != "processing":
                continue
            embedding.embedding = vector
            embedding.status = "completed"
            embedding.processing_error = None
        await session.commit()


async def _mark_failed(embedding_ids: list[uuid.UUID], error: str) -> None:
    identity = get_embedding_identity(settings)
    async with AsyncSessionLocal() as session:
        result = await session.scalars(
            select(ChunkEmbedding).where(
                ChunkEmbedding.id.in_(embedding_ids),
                ChunkEmbedding.status == "processing",
                ChunkEmbedding.model_name == identity.model_name,
                ChunkEmbedding.model_revision == identity.model_revision,
                ChunkEmbedding.dimensions == identity.dimensions,
                ChunkEmbedding.preprocessing_version
                == identity.preprocessing_version,
                ChunkEmbedding.normalization_config == identity.normalization_config,
            )
        )
        for embedding in result.all():
            embedding.status = "failed"
            embedding.processing_error = error[:4000]
        await session.commit()


@celery_app.task(
    bind=True,
    name="app.workers.embedding_tasks.generate_embeddings",
    max_retries=3,
)
def generate_embeddings(self, embedding_ids: list[str]) -> dict[str, int | str]:
    ids = list(dict.fromkeys(str(uuid.UUID(value)) for value in embedding_ids))
    if not ids:
        return {"status": "empty", "completed": 0}
    uuid_ids = [uuid.UUID(value) for value in ids]
    locks = [
        redis_client.lock(
            f"chunk-embedding-lock:{embedding_id}",
            timeout=EMBEDDING_LOCK_TIMEOUT_SECONDS,
            blocking_timeout=0,
        )
        for embedding_id in sorted(ids)
    ]
    acquired = []
    try:
        for lock in locks:
            if not lock.acquire(blocking=False):
                logger.info("embedding_task_already_running", embedding_count=len(ids))
                return {"status": "already_processing", "completed": 0}
            acquired.append(lock)

        try:
            texts = _run_async(
                _reserve_embeddings(
                    uuid_ids,
                    allow_processing=self.request.retries > 0,
                )
            )
            if not texts:
                return {"status": "nothing_pending", "completed": 0}
            service = EmbeddingService(settings)
            vectors = service.encode_documents([content for _, content in texts])
            if not all(lock.owned() for lock in acquired):
                logger.warning(
                    "embedding_lock_lost_before_save",
                    embedding_count=len(texts),
                )
                return {"status": "lock_lost", "completed": 0}
            _run_async(
                _save_embeddings(
                    [
                        (embedding_id, vector)
                        for (embedding_id, _), vector in zip(texts, vectors, strict=True)
                    ]
                )
            )
            logger.info(
                "embedding_batch_completed",
                embedding_count=len(texts),
                model_name=service.identity.model_name,
                model_revision=service.identity.model_revision,
                dimensions=service.identity.dimensions,
            )
            return {"status": "completed", "completed": len(texts)}
        except (EmbeddingError, SQLAlchemyError) as exc:
            if not all(lock.owned() for lock in acquired):
                logger.warning(
                    "embedding_lock_lost_during_failure",
                    embedding_count=len(ids),
                )
                return {"status": "lock_lost", "completed": 0}
            if self.request.retries >= self.max_retries:
                _run_async(_mark_failed(uuid_ids, f"{exc.__class__.__name__}: {exc}"))
                logger.error(
                    "embedding_batch_failed",
                    embedding_count=len(ids),
                    error_category=exc.__class__.__name__,
                )
                return {"status": "failed", "completed": 0}
            raise self.retry(
                exc=exc,
                countdown=min(300, 2 ** self.request.retries),
            )
    finally:
        for lock in reversed(acquired):
            try:
                lock.release()
            except LockError:
                logger.warning("embedding_lock_expired_before_release")
