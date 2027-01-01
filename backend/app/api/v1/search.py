import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.db.session import get_db_session
from app.models.document import Document
from app.repositories.embeddings import embedding_status_counts
from app.schemas.search import SemanticSearchRequest, SemanticSearchResponse
from app.services.embeddings.service import get_embedding_identity
from app.services.retrieval.search_service import SearchService

router = APIRouter(tags=["semantic-search"])


@router.post(
    "/workspaces/{workspace_id}/search",
    response_model=SemanticSearchResponse,
)
async def search_workspace(
    workspace_id: uuid.UUID,
    request: SemanticSearchRequest,
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> SemanticSearchResponse:
    return await SearchService(settings).search(
        session,
        workspace_id,
        request,
    )


@router.get("/documents/{document_id}/embeddings/status")
async def get_embedding_status(
    document_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> dict:
    document = await session.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    identity = get_embedding_identity(settings)
    counts = await embedding_status_counts(session, document_id, identity)
    return {
        "document_id": document.id,
        **counts,
        "model": {
            "name": identity.model_name,
            "revision": identity.model_revision,
            "dimensions": identity.dimensions,
            "preprocessing_version": identity.preprocessing_version,
            "normalization_config": identity.normalization_config,
        },
    }
