import asyncio
import hashlib
import json
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import delete

from app.core.config import get_settings
from app.db.session import AsyncSessionLocal, engine
from app.models.chunk_embedding import ChunkEmbedding
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.user import User
from app.models.workspace import Workspace
from app.repositories.embeddings import semantic_search
from app.repositories.keyword_search import keyword_search
from app.services.embeddings.service import EmbeddingService, get_embedding_identity
from app.services.retrieval.reranker import RerankerService
from app.services.retrieval.rrf import (
    ReciprocalRankFusionResult,
    reciprocal_rank_fusion,
)

if __package__:
    from .metrics import macro_average, metrics_for_ranking
else:
    from metrics import macro_average, metrics_for_ranking


DATASET = (
    Path(__file__).parent
    / "datasets"
    / "phase4_synthetic_retrieval_v1.json"
)


def _stable_vector_order(
    results: list[dict],
    chunk_uuid_to_id: dict[uuid.UUID, str],
) -> list[dict]:
    return sorted(
        results,
        key=lambda result: (
            -result["similarity_score"],
            chunk_uuid_to_id[result["chunk_id"]],
        ),
    )


def _stable_keyword_order(
    results: list[dict],
    chunk_uuid_to_id: dict[uuid.UUID, str],
) -> list[dict]:
    return sorted(
        results,
        key=lambda result: (
            -result["keyword_score"],
            chunk_uuid_to_id[result["chunk_id"]],
        ),
    )


def _stable_fused_order(
    results: list[ReciprocalRankFusionResult],
    chunk_uuid_to_id: dict[uuid.UUID, str],
) -> list[ReciprocalRankFusionResult]:
    return sorted(
        results,
        key=lambda candidate: (
            -candidate.rrf_score,
            candidate.semantic_rank
            if candidate.semantic_rank is not None
            else 10**9,
            candidate.keyword_rank
            if candidate.keyword_rank is not None
            else 10**9,
            chunk_uuid_to_id[candidate.chunk_id],
        ),
    )


def _stable_reranked_order(
    results: list[ReciprocalRankFusionResult],
    scores: dict[uuid.UUID, float],
    chunk_uuid_to_id: dict[uuid.UUID, str],
) -> list[ReciprocalRankFusionResult]:
    return sorted(
        results,
        key=lambda candidate: (
            -scores.get(candidate.chunk_id, float("-inf")),
            -candidate.rrf_score,
            chunk_uuid_to_id[candidate.chunk_id],
        ),
    )


async def evaluate() -> dict:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    settings = get_settings()
    identity = get_embedding_identity(settings)
    if not settings.reranker_enabled:
        raise RuntimeError(
            "The Phase 4 benchmark requires reranker_enabled=true to measure all four modes."
        )

    embedding_service = EmbeddingService(settings)
    reranker_service = RerankerService(settings)
    user_id = uuid.uuid4()
    workspace_id = uuid.uuid4()
    chunk_uuid_to_id: dict[uuid.UUID, str] = {}
    metric_rows: dict[str, list[dict[str, float]]] = {
        "vector": [],
        "keyword": [],
        "hybrid": [],
        "hybrid_reranked": [],
    }
    per_query: list[dict] = []
    k = dataset["evaluation_protocol"]["k"]

    try:
        async with AsyncSessionLocal() as session:
            session.add(
                User(
                    id=user_id,
                    email=f"phase4-eval-{user_id}@example.test",
                    display_name="Temporary Phase 4 evaluation",
                )
            )
            await session.flush()
            session.add(
                Workspace(
                    id=workspace_id,
                    name="Temporary Phase 4 evaluation",
                    owner_id=user_id,
                )
            )
            await session.flush()

            chunks_by_filename: dict[str, list[dict]] = {}
            for item in dataset["chunks"]:
                chunks_by_filename.setdefault(item["filename"], []).append(item)

            document_ids: dict[str, uuid.UUID] = {}
            for filename, document_chunks in chunks_by_filename.items():
                document_id = uuid.uuid4()
                document_ids[filename] = document_id
                session.add(
                    Document(
                        id=document_id,
                        workspace_id=workspace_id,
                        filename=filename,
                        title=filename,
                        content_hash=hashlib.sha256(
                            "\n".join(
                                chunk["content"] for chunk in document_chunks
                            ).encode("utf-8")
                        ).hexdigest(),
                        storage_key=f"phase4-evaluation/{document_id}.pdf",
                        object_key=f"phase4-evaluation/{document_id}.pdf",
                        file_size=0,
                        mime_type="application/pdf",
                        processing_status="completed",
                        status="completed",
                    )
                )

            await session.flush()
            chunks: list[DocumentChunk] = []
            for item in dataset["chunks"]:
                chunk = DocumentChunk(
                    document_id=document_ids[item["filename"]],
                    workspace_id=workspace_id,
                    chunk_index=item["source_chunk_index"],
                    content=item["content"],
                    token_count=item["token_count"],
                    page_start=item["page_start"],
                    page_end=item["page_end"],
                    char_start=0,
                    char_end=len(item["content"]),
                    chunking_strategy="evaluation-snapshot",
                    chunking_version=dataset["dataset_id"],
                )
                session.add(chunk)
                await session.flush()
                chunks.append(chunk)
                chunk_uuid_to_id[chunk.id] = item["id"]

            vectors = await asyncio.to_thread(
                embedding_service.encode_documents,
                [item["content"] for item in dataset["chunks"]],
            )
            for chunk, vector in zip(chunks, vectors, strict=True):
                session.add(
                    ChunkEmbedding(
                        chunk_id=chunk.id,
                        model_name=identity.model_name,
                        model_revision=identity.model_revision,
                        dimensions=identity.dimensions,
                        preprocessing_version=identity.preprocessing_version,
                        normalization_config=identity.normalization_config,
                        embedding=vector,
                        status="completed",
                    )
                )
            await session.commit()

        for item in dataset["queries"]:
            query_vector = await asyncio.to_thread(
                embedding_service.encode_query,
                item["query"],
            )
            async with AsyncSessionLocal() as session:
                vector_results = await semantic_search(
                    session,
                    workspace_id,
                    query_vector,
                    identity,
                    settings.semantic_candidate_count,
                )
                keyword_results = await keyword_search(
                    session,
                    workspace_id,
                    item["query"],
                    settings.fts_language,
                    settings.keyword_candidate_count,
                )

            vector_results = _stable_vector_order(
                vector_results,
                chunk_uuid_to_id,
            )
            keyword_results = _stable_keyword_order(
                keyword_results,
                chunk_uuid_to_id,
            )
            fused_candidates = reciprocal_rank_fusion(
                vector_results,
                keyword_results,
                k=settings.rrf_constant,
                candidate_limit=max(
                    settings.fused_candidate_count,
                    len(vector_results) + len(keyword_results),
                ),
            )
            fused = _stable_fused_order(
                fused_candidates,
                chunk_uuid_to_id,
            )[: settings.fused_candidate_count]
            rerank_candidates = fused[: settings.rerank_candidate_count]
            reranker_scores = await asyncio.to_thread(
                reranker_service.score_pairs,
                item["query"],
                [candidate.metadata["content"] for candidate in rerank_candidates],
            )
            reranker_scores_by_id = {
                candidate.chunk_id: score
                for candidate, score in zip(
                    rerank_candidates,
                    reranker_scores,
                    strict=True,
                )
            }
            reranked = _stable_reranked_order(
                fused,
                reranker_scores_by_id,
                chunk_uuid_to_id,
            )

            ranked_ids = {
                "vector": [
                    chunk_uuid_to_id[result["chunk_id"]]
                    for result in vector_results
                ],
                "keyword": [
                    chunk_uuid_to_id[result["chunk_id"]]
                    for result in keyword_results
                ],
                "hybrid": [
                    chunk_uuid_to_id[candidate.chunk_id]
                    for candidate in fused
                ],
                "hybrid_reranked": [
                    chunk_uuid_to_id[candidate.chunk_id]
                    for candidate in reranked
                ],
            }
            grades = item["grades"]
            query_modes: dict[str, dict] = {}
            for mode, ranking in ranked_ids.items():
                row = metrics_for_ranking(ranking, grades, k)
                metric_rows[mode].append(row)
                query_modes[mode] = {
                    "ranked_chunk_ids": ranking,
                    "metrics": row,
                }
            per_query.append(
                {
                    "query_id": item["id"],
                    "category": item["category"],
                    "query": item["query"],
                    "grades": grades,
                    "hard_negative_ids": item["hard_negative_ids"],
                    "hard_negative_rationales": item["hard_negative_rationales"],
                    "modes": query_modes,
                }
            )

        aggregate_metrics = {
            mode: macro_average(rows) for mode, rows in metric_rows.items()
        }
        return {
            "dataset_id": dataset["dataset_id"],
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "query_count": len(dataset["queries"]),
            "document_count": len(dataset["corpus_snapshot"]["documents"]),
            "chunk_count": len(dataset["chunks"]),
            "k": k,
            "evaluation_protocol": dataset["evaluation_protocol"],
            "evaluation_corpus": {
                **dataset["corpus_snapshot"],
                "chunk_ids": [chunk["id"] for chunk in dataset["chunks"]],
            },
            "models": {
                "embedding": {
                    "name": identity.model_name,
                    "revision": identity.model_revision,
                    "dimensions": identity.dimensions,
                    "preprocessing_version": identity.preprocessing_version,
                    "normalization_config": identity.normalization_config,
                },
                "reranker": {
                    "name": settings.reranker_model_name,
                    "revision": settings.reranker_model_revision,
                    "device": settings.reranker_device,
                },
            },
            "retrieval_configuration": {
                "embedding_device": settings.embedding_device,
                "fts_language": settings.fts_language,
                "semantic_candidates": settings.semantic_candidate_count,
                "keyword_candidates": settings.keyword_candidate_count,
                "rrf_constant": settings.rrf_constant,
                "fused_candidates": settings.fused_candidate_count,
                "rerank_candidates": settings.rerank_candidate_count,
            },
            "execution": {
                "platform": platform.platform(),
                "database_retrieval": "PostgreSQL/pgvector and PostgreSQL full-text search",
                "model_inference": "Configured local embedding and cross-encoder models",
                "temporary_workspace": True,
                "random_sampling": False,
                "tie_break_policy": {
                    "vector": "Descending returned similarity score, then stable snapshot ID.",
                    "keyword": "Descending keyword score, then stable snapshot ID.",
                    "hybrid": "Descending RRF score, semantic rank, keyword rank, then stable snapshot ID.",
                    "hybrid_reranked": "Descending reranker score, RRF score, then stable snapshot ID.",
                    "scope": "Evaluation-only ordering; production retrieval ordering is unchanged.",
                },
                "determinism_notes": "Dataset, query order, and model revisions are fixed. Random database UUIDs do not participate in evaluation tie-breaking. Database candidate selection at an exact tie on a truncated vector or keyword candidate boundary is not controlled by the evaluator.",
            },
            "aggregate_metrics": aggregate_metrics,
            "per_query": per_query,
        }
    finally:
        async with AsyncSessionLocal() as session:
            await session.execute(delete(Workspace).where(Workspace.id == workspace_id))
            await session.execute(delete(User).where(User.id == user_id))
            await session.commit()
        await engine.dispose()


if __name__ == "__main__":
    print(json.dumps(asyncio.run(evaluate()), indent=2))
