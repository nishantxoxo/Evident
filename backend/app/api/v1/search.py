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
from app.repositories.keyword_search import keyword_search
from app.schemas.search import SemanticSearchResult
from app.services.retrieval.reranker import RerankerError, RerankerService
from app.services.retrieval.rrf import reciprocal_rank_fusion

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
    reranker_status: str | None = None

    if request.retrieval_mode == "keyword":
        keyword_results = await keyword_search(
            session,
            workspace_id,
            request.query,
            settings.fts_language,
            request.top_k,
            document_ids,
        )
        results = [
            SemanticSearchResult(
                document_id=result["document_id"],
                chunk_id=result["chunk_id"],
                filename=result["filename"],
                chunk_index=result["chunk_index"],
                content=result["content"],
                page_start=result["page_start"],
                page_end=result["page_end"],
                char_start=result["char_start"],
                char_end=result["char_end"],
                section_path=result["section_path"],
                similarity_score=None,
                model_name=identity.model_name,
                model_revision=identity.model_revision,
                keyword_score=result["keyword_score"],
                keyword_rank=rank,
                final_rank=rank,
                retrieval_mode="keyword",
            )
            for rank, result in enumerate(keyword_results, start=1)
        ]
        return SemanticSearchResponse(
            results=results,
            query=request.query,
            top_k=request.top_k,
            model_name=identity.model_name,
            model_revision=identity.model_revision,
            reranker_status=reranker_status,
        )

    any_embedding_count, compatible_embedding_count = await count_embedding_configurations(
        session,
        workspace_id,
        identity,
        document_ids,
    )
    if request.retrieval_mode == "vector":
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

    semantic_results: list[dict] = []
    if compatible_embedding_count > 0:
        try:
            query_vector = await asyncio.to_thread(
                EmbeddingService(settings).encode_query,
                request.query,
            )
            semantic_results = await semantic_search(
                session,
                workspace_id,
                query_vector,
                identity,
                settings.semantic_candidate_count,
                document_ids,
            )
        except (EmbeddingError, ValueError) as exc:
            if request.retrieval_mode == "vector":
                raise HTTPException(
                    status_code=503,
                    detail="The active embedding model is unavailable",
                ) from exc

    if request.retrieval_mode == "vector":
        results = [
            SemanticSearchResult(
                document_id=result["document_id"],
                chunk_id=result["chunk_id"],
                filename=result["filename"],
                chunk_index=result["chunk_index"],
                content=result["content"],
                page_start=result["page_start"],
                page_end=result["page_end"],
                char_start=result["char_start"],
                char_end=result["char_end"],
                section_path=result["section_path"],
                similarity_score=result["similarity_score"],
                model_name=result["model_name"],
                model_revision=result["model_revision"],
                semantic_rank=rank,
                final_rank=rank,
                retrieval_mode="vector",
            )
            for rank, result in enumerate(
                semantic_results[: request.top_k],
                start=1,
            )
        ]
        return SemanticSearchResponse(
            results=results,
            query=request.query,
            top_k=request.top_k,
            model_name=identity.model_name,
            model_revision=identity.model_revision,
            reranker_status=reranker_status,
        )

    keyword_results = await keyword_search(
        session,
        workspace_id,
        request.query,
        settings.fts_language,
        settings.keyword_candidate_count,
        document_ids,
    )
    rrf_constant = request.rrf_constant or settings.rrf_constant
    fused = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
        k=rrf_constant,
        candidate_limit=settings.fused_candidate_count,
    )
    reranker_scores: dict[str, float] = {}
    if request.retrieval_mode == "hybrid_reranked":
        if not settings.reranker_enabled:
            reranker_status = "disabled"
        elif fused:
            rerank_limit = request.rerank_top_n or settings.rerank_candidate_count
            rerank_candidates = fused[:rerank_limit]
            try:
                reranker_scores_values = await asyncio.to_thread(
                    RerankerService(settings).score_pairs,
                    request.query,
                    [candidate.metadata["content"] for candidate in rerank_candidates],
                )
                reranker_scores = {
                    str(candidate.chunk_id): score
                    for candidate, score in zip(
                        rerank_candidates,
                        reranker_scores_values,
                        strict=True,
                    )
                }
                reranker_status = "success"
            except RerankerError:
                reranker_status = "fallback"
        else:
            reranker_status = "not_run"

    if reranker_scores:
        fused = sorted(
            fused,
            key=lambda candidate: (
                -reranker_scores.get(str(candidate.chunk_id), float("-inf")),
                -candidate.rrf_score,
                str(candidate.chunk_id),
            ),
        )

    results: list[SemanticSearchResult] = []
    for rank, candidate in enumerate(fused[: request.top_k], start=1):
        metadata = candidate.metadata
        reranker_score = reranker_scores.get(str(candidate.chunk_id))
        results.append(
            SemanticSearchResult(
                document_id=metadata["document_id"],
                chunk_id=candidate.chunk_id,
                filename=metadata["filename"],
                chunk_index=metadata["chunk_index"],
                content=metadata["content"],
                page_start=metadata["page_start"],
                page_end=metadata["page_end"],
                char_start=metadata["char_start"],
                char_end=metadata["char_end"],
                section_path=metadata["section_path"],
                similarity_score=candidate.semantic_score,
                model_name=metadata.get("model_name", identity.model_name),
                model_revision=metadata.get("model_revision", identity.model_revision),
                keyword_score=candidate.keyword_score,
                semantic_rank=candidate.semantic_rank,
                keyword_rank=candidate.keyword_rank,
                rrf_score=candidate.rrf_score,
                reranker_score=reranker_score,
                final_rank=rank,
                retrieval_mode=request.retrieval_mode,
            )
        )
    return SemanticSearchResponse(
        results=results,
        query=request.query,
        top_k=request.top_k,
        model_name=identity.model_name,
        model_revision=identity.model_revision,
        reranker_status=reranker_status,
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
