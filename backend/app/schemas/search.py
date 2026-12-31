from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class SemanticSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=50)
    document_ids: list[UUID] | None = None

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
    similarity_score: float
    model_name: str
    model_revision: str


class SemanticSearchResponse(BaseModel):
    results: list[SemanticSearchResult]
    query: str
    top_k: int
    model_name: str
    model_revision: str
