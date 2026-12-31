import asyncio
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import EmbeddingError
from app.db.session import get_db_session
from app.models.document import Document
from app.models.workspace import Workspace
from app.repositories.embeddings import (
    count_completed_embeddings,
    count_embedding_configurations,
    count_workspace_documents,
    embedding_status_counts,
    semantic_search,
)
from app.schemas.search import SemanticSearchRequest, SemanticSearchResponse
from app.services.embeddings.service import EmbeddingService, get_embedding_identity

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
    workspace = await session.get(Workspace, workspace_id)
    if workspace is None:
        raise HTTPException(status_code=404, detail="Workspace not found")

    document_ids = list(dict.fromkeys(request.document_ids or [])) or None
    workspace_document_count = await count_workspace_documents(
        session,
        workspace_id,
        document_ids,
    )
    if document_ids is not None and workspace_document_count != len(document_ids):
        raise HTTPException(
            status_code=404,
            detail="One or more documents are not available in this workspace",
        )
    if workspace_document_count == 0:
        raise HTTPException(
            status_code=404,
            detail="No documents are available in this workspace",
        )

    identity = get_embedding_identity(settings)
    any_embedding_count, compatible_embedding_count = await count_embedding_configurations(
        session,
        workspace_id,
        identity,
        document_ids,
    )
    if any_embedding_count > 0 and compatible_embedding_count == 0:
        raise HTTPException(
            status_code=409,
            detail="Workspace embeddings do not match the active model configuration",
        )

    completed_count = await count_completed_embeddings(
        session,
        workspace_id,
        identity,
        document_ids,
    )
    if completed_count == 0:
        raise HTTPException(
            status_code=409,
            detail="No completed compatible embeddings are available yet",
        )

    try:
        query_vector = await asyncio.to_thread(
            EmbeddingService(settings).encode_query,
            request.query,
        )
    except (EmbeddingError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail="The active embedding model is unavailable",
        ) from exc

    results = await semantic_search(
        session,
        workspace_id,
        query_vector,
        identity,
        request.top_k,
        document_ids,
    )
    return SemanticSearchResponse(
        results=results,
        query=request.query,
        top_k=request.top_k,
        model_name=identity.model_name,
        model_revision=identity.model_revision,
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
