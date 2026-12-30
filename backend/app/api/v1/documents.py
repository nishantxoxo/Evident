import uuid
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import PermanentParsingError, StorageError
from app.db.session import get_db_session
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.workspace import Workspace
from app.repositories.documents import count_chunks, list_documents
from app.schemas.documents import DocumentListResponse, DocumentResponse
from app.services.ingestion.upload import upload_pdf
from app.services.storage import MinioStorage, ObjectStorage

router = APIRouter(tags=["documents"])


def get_storage(settings: Settings = Depends(get_settings)) -> ObjectStorage:
    return MinioStorage(settings)


@router.post("/workspaces/{workspace_id}/documents", response_model=DocumentResponse)
async def upload_document(
    workspace_id: uuid.UUID,
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
    storage: ObjectStorage = Depends(get_storage),
) -> Document:
    try:
        document, duplicate = await upload_pdf(
            session=session,
            storage=storage,
            workspace_id=workspace_id,
            upload=file,
            max_size_bytes=settings.max_upload_size_bytes,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except PermanentParsingError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StorageError as exc:
        raise HTTPException(status_code=502, detail="Object storage unavailable") from exc

    if document is None:
        raise HTTPException(status_code=500, detail="Upload could not be completed")
    if not duplicate:
        from app.workers.celery_app import celery_app

        celery_app.send_task(
            "app.workers.tasks.ingest_document",
            args=[str(document.id), str(document.workspace_id)],
        )

    return document


@router.get("/workspaces/{workspace_id}/documents", response_model=DocumentListResponse)
async def get_documents(
    workspace_id: uuid.UUID,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    session: AsyncSession = Depends(get_db_session),
) -> DocumentListResponse:
    workspace = await session.scalar(select(Workspace).where(Workspace.id == workspace_id))
    if workspace is None:
        raise HTTPException(status_code=404, detail="Workspace not found")
    items, total = await list_documents(session, workspace_id, page, page_size)
    return DocumentListResponse(
        items=[DocumentResponse.model_validate(item) for item in items],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/documents/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
) -> Document:
    document = await session.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@router.get("/documents/{document_id}/status")
async def get_document_status(
    document_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
) -> dict:
    document = await session.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return {
        "document_id": document.id,
        "workspace_id": document.workspace_id,
        "processing_status": document.processing_status,
        "page_count": document.page_count,
        "chunk_count": await count_chunks(session, document.id),
        "processing_error": document.processing_error,
        "processed_at": document.processed_at,
    }


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
    storage: ObjectStorage = Depends(get_storage),
) -> None:
    document = await session.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    try:
        storage.delete(document.storage_key)
    except StorageError as exc:
        raise HTTPException(status_code=502, detail="Object storage unavailable") from exc

    await session.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document.id))
    await session.delete(document)
    await session.commit()


@router.post("/documents/{document_id}/reprocess", response_model=DocumentResponse)
async def reprocess_document(
    document_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
) -> Document:
    document = await session.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    if document.processing_status not in {"failed", "requires_ocr"}:
        raise HTTPException(
            status_code=409,
            detail="Only failed or OCR-required documents can be reprocessed",
        )

    await session.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document.id))
    document.processing_status = "queued"
    document.status = "queued"
    document.processing_error = None
    document.processed_at = None
    await session.commit()
    await session.refresh(document)

    from app.workers.celery_app import celery_app

    celery_app.send_task(
        "app.workers.tasks.ingest_document",
        args=[str(document.id), str(document.workspace_id)],
    )
    return document
