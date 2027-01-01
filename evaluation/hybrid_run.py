import asyncio
import json
import platform
import time
import uuid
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
from app.services.retrieval.rrf import reciprocal_rank_fusion
from metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k


DATASET = Path(__file__).parent / "datasets" / "semantic_search_smoke.json"
K = 3


async def evaluate() -> dict:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    settings = get_settings()
    identity = get_embedding_identity(settings)
    embedding_service = EmbeddingService(settings)
    reranker_service = RerankerService(settings)
    user_id = uuid.uuid4()
    workspace_id = uuid.uuid4()
    chunk_ids: dict[str, uuid.UUID] = {}
    timings: dict[str, list[float]] = {
        "query_embedding_ms": [],
        "semantic_db_ms": [],
        "keyword_db_ms": [],
        "rrf_ms": [],
        "rerank_ms": [],
        "total_ms": [],
    }

    try:
        async with AsyncSessionLocal() as session:
            session.add(
                User(
                    id=user_id,
                    email=f"hybrid-eval-{user_id}@example.test",
                    display_name="Temporary hybrid evaluation",
                )
            )
            await session.flush()
            session.add(
                Workspace(
                    id=workspace_id,
                    name="Temporary hybrid evaluation",
                    owner_id=user_id,
                )
            )
            await session.flush()

            chunks: list[DocumentChunk] = []
            for item in dataset["chunks"]:
                document_id = uuid.uuid4()
                session.add(
                    Document(
                        id=document_id,
                        workspace_id=workspace_id,
                        filename=item["filename"],
                        title=item["filename"],
                        content_hash=uuid.uuid4().hex + uuid.uuid4().hex[:32],
                        storage_key=f"hybrid-evaluation/{document_id}.pdf",
                        object_key=f"hybrid-evaluation/{document_id}.pdf",
                        file_size=0,
                        mime_type="application/pdf",
                        processing_status="completed",
                        status="completed",
                    )
                )
                await session.flush()
                chunk = DocumentChunk(
                    document_id=document_id,
                    workspace_id=workspace_id,
                    chunk_index=0,
                    content=item["content"],
                    token_count=len(item["content"].split()),
                    page_start=1,
                    page_end=1,
                    char_start=0,
                    char_end=len(item["content"]),
                    chunking_strategy="evaluation",
                    chunking_version="1",
                )
                session.add(chunk)
                await session.flush()
                chunks.append(chunk)
                chunk_ids[item["id"]] = chunk.id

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

        metric_rows: dict[str, list[dict[str, float]]] = {
            "vector": [],
            "keyword": [],
            "hybrid": [],
            "hybrid_reranked": [],
        }
        for item in dataset["queries"]:
            total_started = time.perf_counter()
            relevant = set(item["relevant_chunk_ids"])

            started = time.perf_counter()
            query_vector = await asyncio.to_thread(
                embedding_service.encode_query,
                item["query"],
            )
            timings["query_embedding_ms"].append(time.perf_counter() - started)

            async with AsyncSessionLocal() as session:
                started = time.perf_counter()
                vector_results = await semantic_search(
                    session,
                    workspace_id,
                    query_vector,
                    identity,
                    settings.semantic_candidate_count,
                )
                timings["semantic_db_ms"].append(time.perf_counter() - started)

                started = time.perf_counter()
                keyword_results = await keyword_search(
                    session,
                    workspace_id,
                    item["query"],
                    settings.fts_language,
                    settings.keyword_candidate_count,
                )
                timings["keyword_db_ms"].append(time.perf_counter() - started)

            started = time.perf_counter()
            fused = reciprocal_rank_fusion(
                vector_results,
                keyword_results,
                k=settings.rrf_constant,
                candidate_limit=settings.fused_candidate_count,
            )
            timings["rrf_ms"].append(time.perf_counter() - started)

            rerank_candidates = fused[: settings.rerank_candidate_count]
            started = time.perf_counter()
            rerank_scores = await asyncio.to_thread(
                reranker_service.score_pairs,
                item["query"],
                [candidate.metadata["content"] for candidate in rerank_candidates],
            )
            timings["rerank_ms"].append(time.perf_counter() - started)
            reranked = sorted(
                zip(rerank_candidates, rerank_scores, strict=True),
                key=lambda pair: (-pair[1], -pair[0].rrf_score, str(pair[0].chunk_id)),
            )

            rankings = {
                "vector": [
                    next(slug for slug, chunk_id in chunk_ids.items() if chunk_id == result["chunk_id"])
                    for result in vector_results[:K]
                ],
                "keyword": [
                    next(slug for slug, chunk_id in chunk_ids.items() if chunk_id == result["chunk_id"])
                    for result in keyword_results[:K]
                ],
                "hybrid": [
                    next(slug for slug, chunk_id in chunk_ids.items() if chunk_id == result.chunk_id)
                    for result in fused[:K]
                ],
                "hybrid_reranked": [
                    next(slug for slug, chunk_id in chunk_ids.items() if chunk_id == candidate.chunk_id)
                    for candidate, _ in reranked[:K]
                ],
            }
            for strategy, ranked_ids in rankings.items():
                metric_rows[strategy].append(
                    {
                        "recall_at_k": recall_at_k(ranked_ids, relevant, K),
                        "precision_at_k": precision_at_k(ranked_ids, relevant, K),
                        "mrr": mrr(ranked_ids, relevant),
                        "ndcg_at_k": ndcg_at_k(ranked_ids, relevant, K),
                    }
                )
            timings["total_ms"].append(time.perf_counter() - total_started)

        return {
            "queries": len(dataset["queries"]),
            "chunks": len(dataset["chunks"]),
            "k": K,
            "hardware": {
                "platform": platform.platform(),
                "reranker_device": settings.reranker_device,
                "embedding_device": settings.embedding_device,
            },
            "models": {
                "embedding_name": identity.model_name,
                "embedding_revision": identity.model_revision,
                "reranker_name": settings.reranker_model_name,
                "reranker_revision": settings.reranker_model_revision,
            },
            "configuration": {
                "rrf_constant": settings.rrf_constant,
                "semantic_candidates": settings.semantic_candidate_count,
                "keyword_candidates": settings.keyword_candidate_count,
                "fused_candidates": settings.fused_candidate_count,
                "rerank_candidates": settings.rerank_candidate_count,
            },
            "metrics": {
                strategy: {
                    name: sum(row[name] for row in rows) / len(rows)
                    for name in rows[0]
                }
                for strategy, rows in metric_rows.items()
            },
            "latencies_ms": {
                name: sum(values) * 1000 / len(values)
                for name, values in timings.items()
            },
        }
    finally:
        async with AsyncSessionLocal() as session:
            await session.execute(delete(Workspace).where(Workspace.id == workspace_id))
            await session.execute(delete(User).where(User.id == user_id))
            await session.commit()
        await engine.dispose()


if __name__ == "__main__":
    print(json.dumps(asyncio.run(evaluate()), indent=2))
