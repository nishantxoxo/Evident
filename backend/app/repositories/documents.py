import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document
from app.models.document_chunk import DocumentChunk


async def get_workspace(session: AsyncSession, workspace_id: uuid.UUID):
    from app.models.workspace import Workspace

    return await session.scalar(select(Workspace).where(Workspace.id == workspace_id))


async def find_document_by_hash(
    session: AsyncSession,
    workspace_id: uuid.UUID,
    content_hash: str,
) -> Document | None:
    return await session.scalar(
        select(Document).where(
            Document.workspace_id == workspace_id,
            Document.content_hash == content_hash,
        )
    )


async def list_documents(
    session: AsyncSession,
    workspace_id: uuid.UUID,
    page: int,
    page_size: int,
) -> tuple[list[Document], int]:
    count = await session.scalar(
        select(func.count(Document.id)).where(Document.workspace_id == workspace_id)
    )
    result = await session.scalars(
        select(Document)
        .where(Document.workspace_id == workspace_id)
        .order_by(Document.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    return list(result.all()), count or 0


async def count_chunks(session: AsyncSession, document_id: uuid.UUID) -> int:
    return await session.scalar(
        select(func.count(DocumentChunk.id)).where(DocumentChunk.document_id == document_id)
    ) or 0
