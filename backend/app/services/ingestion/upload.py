import hashlib
import uuid

import fitz
from fastapi import UploadFile
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import PermanentParsingError, StorageError
from app.models.document import Document
from app.repositories.documents import find_document_by_hash, get_workspace
from app.services.storage import ObjectStorage


PDF_SIGNATURE = b"%PDF-"


async def upload_pdf(
    session: AsyncSession,
    storage: ObjectStorage,
    workspace_id: uuid.UUID,
    upload: UploadFile,
    max_size_bytes: int,
) -> tuple[Document | None, bool]:
    if upload.filename is None or not upload.filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported")
    if upload.content_type not in {"application/pdf", "application/x-pdf"}:
        raise ValueError("File MIME type must be application/pdf")

    chunks: list[bytes] = []
    digest = hashlib.sha256()
    size = 0
    while True:
        block = await upload.read(1024 * 1024)
        if not block:
            break
        size += len(block)
        if size > max_size_bytes:
            raise ValueError("PDF exceeds the configured maximum file size")
        digest.update(block)
        chunks.append(block)

    data = b"".join(chunks)
    if not data:
        raise ValueError("PDF file is empty")
    if not data.startswith(PDF_SIGNATURE):
        raise ValueError("File signature is not a PDF")

    try:
        pdf = fitz.open(stream=data, filetype="pdf")
        if pdf.page_count < 1:
            raise PermanentParsingError("PDF contains no pages")
        pdf.close()
    except PermanentParsingError:
        raise
    except Exception as exc:
        raise PermanentParsingError("PDF is malformed or corrupted") from exc

    if await get_workspace(session, workspace_id) is None:
        raise LookupError("Workspace not found")

    content_hash = digest.hexdigest()
    existing = await find_document_by_hash(session, workspace_id, content_hash)
    if existing is not None:
        return existing, True

    storage_key = f"workspaces/{workspace_id}/documents/{uuid.uuid4()}/{upload.filename}"
    try:
        storage.upload(storage_key, data, "application/pdf")
    except StorageError:
        raise

    document = Document(
        workspace_id=workspace_id,
        filename=upload.filename,
        title=upload.filename,
        content_hash=content_hash,
        storage_key=storage_key,
        object_key=storage_key,
        file_size=size,
        mime_type="application/pdf",
        processing_status="queued",
        status="queued",
    )
    session.add(document)
    try:
        await session.commit()
        await session.refresh(document)
        return document, False
    except IntegrityError:
        await session.rollback()
        storage.delete(storage_key)
        duplicate = await find_document_by_hash(session, workspace_id, content_hash)
        if duplicate is None:
            raise
        return duplicate, True
