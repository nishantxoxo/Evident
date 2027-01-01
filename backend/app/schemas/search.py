from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class SemanticSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=50)
    document_ids: list[UUID] | None = None
    retrieval_mode: Literal["vector", "keyword", "hybrid", "hybrid_reranked"] = "vector"
    rrf_constant: int | None = Field(default=None, ge=1, le=1000)
    rerank_top_n: int | None = Field(default=None, ge=1, le=100)

    @field_validator("query")
    @classmethod
    def query_must_contain_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Query must not be empty")
        return value.strip()


class SemanticSearchResult(BaseModel):
    document_id: UUID
    chunk_id: UUID
    filename: str
    chunk_index: int
    content: str
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    section_path: str | None
    similarity_score: float | None
    model_name: str
    model_revision: str
    keyword_score: float | None = None
    semantic_rank: int | None = None
    keyword_rank: int | None = None
    rrf_score: float | None = None
    reranker_score: float | None = None
    final_rank: int | None = None
    retrieval_mode: str


class SemanticSearchResponse(BaseModel):
    results: list[SemanticSearchResult]
    query: str
    top_k: int
    model_name: str
    model_revision: str
    reranker_status: Literal["success", "fallback", "disabled", "not_run"] | None = None
