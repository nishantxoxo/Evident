import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document
from app.models.document_chunk import DocumentChunk


async def keyword_search(
    session: AsyncSession,
    workspace_id: uuid.UUID,
    query: str,
    search_config: str,
    top_k: int,
    document_ids: list[uuid.UUID] | None = None,
) -> list[dict]:
    if not query.strip():
        return []
    ts_query = func.websearch_to_tsquery(search_config, query)
    score = func.ts_rank_cd(DocumentChunk.search_vector, ts_query).label(
        "keyword_score"
    )
    statement = (
        select(DocumentChunk, Document, score)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(
            Document.workspace_id == workspace_id,
            DocumentChunk.search_vector.op("@@")(ts_query),
        )
    )
    if document_ids is not None:
        statement = statement.where(Document.id.in_(document_ids))
    result = await session.execute(
        statement.order_by(score.desc(), DocumentChunk.id.asc()).limit(top_k)
    )

    return [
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
            "similarity_score": None,
            "keyword_score": float(keyword_score),
        }
        for chunk, document, keyword_score in result.all()
    ]
