import uuid
from datetime import datetime, timedelta, timezone

import structlog
from sqlalchemy import and_, or_, select
from sqlalchemy.dialects.postgresql import insert

from app.core.config import get_settings
from app.db.session import AsyncSessionLocal
from app.models.chunk_embedding import ChunkEmbedding
from app.models.document_chunk import DocumentChunk
from app.services.embeddings.constants import EMBEDDING_STALE_AFTER_SECONDS
from app.services.embeddings.service import get_embedding_identity

logger = structlog.get_logger("evident.embedding_backfill")


async def backfill_pending_embeddings(
    batch_size: int = 250,
    max_chunks: int | None = None,
    document_id: uuid.UUID | None = None,
) -> int:
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero")
    settings = get_settings()
    identity = get_embedding_identity(settings)
    last_chunk_id: uuid.UUID | None = None
    dispatched = 0

    while max_chunks is None or dispatched < max_chunks:
        page_size = batch_size
        if max_chunks is not None:
            page_size = min(page_size, max_chunks - dispatched)

        identity_join = and_(
            ChunkEmbedding.chunk_id == DocumentChunk.id,
            ChunkEmbedding.model_name == identity.model_name,
            ChunkEmbedding.model_revision == identity.model_revision,
            ChunkEmbedding.dimensions == identity.dimensions,
            ChunkEmbedding.preprocessing_version == identity.preprocessing_version,
            ChunkEmbedding.normalization_config == identity.normalization_config,
        )
        stale_before = datetime.now(timezone.utc) - timedelta(
            seconds=EMBEDDING_STALE_AFTER_SECONDS
        )
        statement = (
            select(DocumentChunk.id, ChunkEmbedding.id, ChunkEmbedding.status)
            .outerjoin(ChunkEmbedding, identity_join)
            .where(
                or_(
                    ChunkEmbedding.id.is_(None),
                    ChunkEmbedding.status.in_(["pending", "failed"]),
                    and_(
                        ChunkEmbedding.status == "processing",
                        ChunkEmbedding.updated_at < stale_before,
                    ),
                )
            )
            .order_by(DocumentChunk.id)
            .limit(page_size)
        )
        if document_id is not None:
            statement = statement.where(DocumentChunk.document_id == document_id)
        if last_chunk_id is not None:
            statement = statement.where(DocumentChunk.id > last_chunk_id)

        async with AsyncSessionLocal() as session:
            rows = (await session.execute(statement)).all()
            if not rows:
                break

            last_chunk_id = rows[-1][0]
            missing = [
                {
                    "id": uuid.uuid4(),
                    "chunk_id": chunk_id,
                    "model_name": identity.model_name,
                    "model_revision": identity.model_revision,
                    "dimensions": identity.dimensions,
                    "preprocessing_version": identity.preprocessing_version,
                    "normalization_config": identity.normalization_config,
                    "status": "pending",
                }
                for chunk_id, embedding_id, _ in rows
                if embedding_id is None
            ]
            pending_ids = [
                embedding_id
                for _, embedding_id, _ in rows
                if embedding_id is not None
            ]
            if missing:
                inserted = await session.execute(
                    insert(ChunkEmbedding)
                    .values(missing)
                    .on_conflict_do_nothing(constraint="uq_chunk_embedding_identity")
                    .returning(ChunkEmbedding.id)
                )
                pending_ids.extend(inserted.scalars().all())

            if pending_ids:
                result = await session.scalars(
                    select(ChunkEmbedding).where(ChunkEmbedding.id.in_(pending_ids))
                )
                embeddings = result.all()
                for embedding in embeddings:
                    embedding.status = "pending"
                    embedding.processing_error = None
                await session.commit()
            else:
                embeddings = []

            embedding_ids = [str(embedding.id) for embedding in embeddings]
            for offset in range(0, len(embedding_ids), settings.embedding_batch_size):
                group = embedding_ids[offset : offset + settings.embedding_batch_size]
                try:
                    from app.workers.celery_app import celery_app

                    celery_app.send_task(
                        "app.workers.embedding_tasks.generate_embeddings",
                        args=[group],
                    )
                except Exception:
                    logger.exception(
                        "embedding_backfill_enqueue_failed",
                        batch_size=len(group),
                    )
                    raise
            dispatched += len(embedding_ids)

    return dispatched
