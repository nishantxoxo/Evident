import uuid
from dataclasses import dataclass


@dataclass(frozen=True)
class ReciprocalRankFusionResult:
    chunk_id: uuid.UUID
    rrf_score: float
    semantic_rank: int | None
    keyword_rank: int | None
    semantic_score: float | None
    keyword_score: float | None
    metadata: dict


def reciprocal_rank_fusion(
    semantic_results: list[dict],
    keyword_results: list[dict],
    k: int = 60,
    candidate_limit: int = 30,
) -> list[ReciprocalRankFusionResult]:
    if k < 1:
        raise ValueError("RRF constant must be positive")
    if candidate_limit < 1:
        raise ValueError("RRF candidate limit must be positive")

    fused: dict[str, dict] = {}
    for rank, result in enumerate(semantic_results, start=1):
        chunk_id = result["chunk_id"]
        key = str(chunk_id)
        entry = fused.setdefault(
            key,
            {
                "chunk_id": chunk_id,
                "rrf_score": 0.0,
                "semantic_rank": None,
                "keyword_rank": None,
                "semantic_score": None,
                "keyword_score": None,
                "metadata": dict(result),
            },
        )
        entry["rrf_score"] += 1.0 / (k + rank)
        entry["semantic_rank"] = rank
        entry["semantic_score"] = result.get("similarity_score")

    for rank, result in enumerate(keyword_results, start=1):
        chunk_id = result["chunk_id"]
        key = str(chunk_id)
        entry = fused.setdefault(
            key,
            {
                "chunk_id": chunk_id,
                "rrf_score": 0.0,
                "semantic_rank": None,
                "keyword_rank": None,
                "semantic_score": None,
                "keyword_score": None,
                "metadata": dict(result),
            },
        )
        entry["rrf_score"] += 1.0 / (k + rank)
        entry["keyword_rank"] = rank
        entry["keyword_score"] = result.get("keyword_score")
        entry["metadata"].update(result)

    ordered = sorted(
        fused.values(),
        key=lambda entry: (
            -entry["rrf_score"],
            entry["semantic_rank"] if entry["semantic_rank"] is not None else 10**9,
            entry["keyword_rank"] if entry["keyword_rank"] is not None else 10**9,
            str(entry["chunk_id"]),
        ),
    )
    return [
        ReciprocalRankFusionResult(
            chunk_id=entry["chunk_id"],
            rrf_score=entry["rrf_score"],
            semantic_rank=entry["semantic_rank"],
            keyword_rank=entry["keyword_rank"],
            semantic_score=entry["semantic_score"],
            keyword_score=entry["keyword_score"],
            metadata=entry["metadata"],
        )
        for entry in ordered[:candidate_limit]
    ]
