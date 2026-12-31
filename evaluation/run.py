import asyncio
import json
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
from app.services.embeddings.service import EmbeddingService, get_embedding_identity
from metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k

DATASET = Path(__file__).parent / "datasets" / "semantic_search_smoke.json"
K = 3


async def evaluate() -> dict:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    settings = get_settings()
    identity = get_embedding_identity(settings)
    service = EmbeddingService(settings)
    user_id = uuid.uuid4()
    workspace_id = uuid.uuid4()
    chunk_ids: dict[str, uuid.UUID] = {}
    query_latencies: list[float] = []
    db_latencies: list[float] = []
    metric_rows: list[dict[str, float]] = []

    try:
        async with AsyncSessionLocal() as session:
            session.add(
                User(
                    id=user_id,
                    email=f"evident-eval-{user_id}@example.test",
                    display_name="Temporary semantic evaluation",
                )
            )
            await session.flush()
            session.add(
                Workspace(
                    id=workspace_id,
                    name="Temporary semantic evaluation",
                    owner_id=user_id,
                )
            )
            await session.flush()

            chunks: list[DocumentChunk] = []
            for index, item in enumerate(dataset["chunks"]):
                document_id = uuid.uuid4()
                session.add(
                    Document(
                        id=document_id,
                        workspace_id=workspace_id,
                        filename=item["filename"],
                        title=item["filename"],
                        content_hash=uuid.uuid4().hex + uuid.uuid4().hex[:32],
                        storage_key=f"evaluation/{document_id}.pdf",
                        object_key=f"evaluation/{document_id}.pdf",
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
                service.encode_documents,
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
            started = time.perf_counter()
            vector = await asyncio.to_thread(service.encode_query, item["query"])
            query_latencies.append(time.perf_counter() - started)

            async with AsyncSessionLocal() as session:
                started = time.perf_counter()
                matches = await semantic_search(
                    session,
                    workspace_id,
                    vector,
                    identity,
                    K,
                )
                db_latencies.append(time.perf_counter() - started)

            ranked_ids = [
                next(slug for slug, chunk_id in chunk_ids.items() if chunk_id == match["chunk_id"])
                for match in matches
            ]
            relevant = set(item["relevant_chunk_ids"])
            metric_rows.append(
                {
                    "recall_at_k": recall_at_k(ranked_ids, relevant, K),
                    "precision_at_k": precision_at_k(ranked_ids, relevant, K),
                    "mrr": mrr(ranked_ids, relevant),
                    "ndcg_at_k": ndcg_at_k(ranked_ids, relevant, K),
                }
            )

        metric_names = metric_rows[0].keys()
        return {
            "queries": len(dataset["queries"]),
            "k": K,
            "model": identity.model_name,
            "revision": identity.model_revision,
            "mean_query_embedding_ms": sum(query_latencies) * 1000 / len(query_latencies),
            "mean_db_retrieval_ms": sum(db_latencies) * 1000 / len(db_latencies),
            "metrics": {
                name: sum(row[name] for row in metric_rows) / len(metric_rows)
                for name in metric_names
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
