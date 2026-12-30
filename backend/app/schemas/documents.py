from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel


ProcessingStatus = Literal[
    "uploaded",
    "queued",
    "processing",
    "completed",
    "failed",
    "requires_ocr",
]


class DocumentResponse(BaseModel):
    id: UUID
    workspace_id: UUID
    filename: str
    content_hash: str
    file_size: int
    mime_type: str
    page_count: int | None
    processing_status: ProcessingStatus
    processing_error: str | None = None
    created_at: datetime
    updated_at: datetime
    processed_at: datetime | None = None

    model_config = {"from_attributes": True}


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    total: int
    page: int
    page_size: int
