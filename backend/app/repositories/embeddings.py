import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.chunk_embedding import ChunkEmbedding
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.embeddings.service import EmbeddingIdentity


def compatible_embedding_filter(identity: EmbeddingIdentity):
    return (
        ChunkEmbedding.model_name == identity.model_name,
        ChunkEmbedding.model_revision == identity.model_revision,
        ChunkEmbedding.dimensions == identity.dimensions,
        ChunkEmbedding.preprocessing_version == identity.preprocessing_version,
        ChunkEmbedding.normalization_config == identity.normalization_config,
    )


async def semantic_search(
    session: AsyncSession,
    workspace_id: uuid.UUID,
    query_vector: list[float],
    identity: EmbeddingIdentity,
    top_k: int,
    document_ids: list[uuid.UUID] | None = None,
) -> list[dict]:
    distance = ChunkEmbedding.embedding.cosine_distance(query_vector).label("distance")
    statement = (
        select(DocumentChunk, Document, ChunkEmbedding, distance)
        .join(Document, Document.id == DocumentChunk.document_id)
        .join(ChunkEmbedding, ChunkEmbedding.chunk_id == DocumentChunk.id)
        .where(
            Document.workspace_id == workspace_id,
            ChunkEmbedding.status == "completed",
            ChunkEmbedding.embedding.is_not(None),
            *compatible_embedding_filter(identity),
        )
    )
    if document_ids is not None:
        statement = statement.where(Document.id.in_(document_ids))
    result = await session.execute(statement.order_by(distance).limit(top_k))

    matches: list[dict] = []
    for chunk, document, embedding, cosine_distance in result.all():
        matches.append(
            {
                "document_id": document.id,
                "chunk_id": chunk.id,
                "filename": document.filename,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                "section_path": chunk.section_path,
                "similarity_score": max(-1.0, min(1.0, 1.0 - float(cosine_distance))),
                "model_name": embedding.model_name,
                "model_revision": embedding.model_revision,
            }
        )
    return matches


async def embedding_status_counts(
    session: AsyncSession,
    document_id: uuid.UUID,
    identity: EmbeddingIdentity,
) -> dict[str, int]:
    total = await session.scalar(
        select(func.count(DocumentChunk.id)).where(
            DocumentChunk.document_id == document_id
        )
    ) or 0
    result = await session.execute(
        select(ChunkEmbedding.status, func.count(ChunkEmbedding.id))
        .join(DocumentChunk, DocumentChunk.id == ChunkEmbedding.chunk_id)
        .where(
            DocumentChunk.document_id == document_id,
            *compatible_embedding_filter(identity),
        )
        .group_by(ChunkEmbedding.status)
    )
    counts = {status: count for status, count in result.all()}
    completed = counts.get("completed", 0)
    processing = counts.get("processing", 0)
    failed = counts.get("failed", 0)
    pending = max(0, total - completed - processing - failed)
    return {
        "total_chunks": total,
        "pending_embeddings": pending,
        "processing_embeddings": processing,
        "completed_embeddings": completed,
        "failed_embeddings": failed,
    }


async def count_workspace_documents(
    session: AsyncSession,
    workspace_id: uuid.UUID,
    document_ids: list[uuid.UUID] | None = None,
) -> int:
    statement = select(func.count(Document.id)).where(Document.workspace_id == workspace_id)
    if document_ids is not None:
        statement = statement.where(Document.id.in_(document_ids))
    return await session.scalar(statement) or 0


async def count_embedding_configurations(
    session: AsyncSession,
    workspace_id: uuid.UUID,
    identity: EmbeddingIdentity,
    document_ids: list[uuid.UUID] | None = None,
) -> tuple[int, int]:
    base = (
        select(func.count(ChunkEmbedding.id))
        .join(DocumentChunk, DocumentChunk.id == ChunkEmbedding.chunk_id)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(Document.workspace_id == workspace_id)
    )
    if document_ids is not None:
        base = base.where(Document.id.in_(document_ids))
    any_identity_count = await session.scalar(base)
    compatible_count = await session.scalar(
        base.where(*compatible_embedding_filter(identity))
    )
    return any_identity_count or 0, compatible_count or 0


async def count_completed_embeddings(
    session: AsyncSession,
    workspace_id: uuid.UUID,
    identity: EmbeddingIdentity,
    document_ids: list[uuid.UUID] | None = None,
) -> int:
    statement = (
        select(func.count(ChunkEmbedding.id))
        .join(DocumentChunk, DocumentChunk.id == ChunkEmbedding.chunk_id)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(
            Document.workspace_id == workspace_id,
            ChunkEmbedding.status == "completed",
            ChunkEmbedding.embedding.is_not(None),
            *compatible_embedding_filter(identity),
        )
    )
    if document_ids is not None:
        statement = statement.where(Document.id.in_(document_ids))
    return await session.scalar(statement) or 0
