from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator


class GeneratedCitation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    evidence_id: str = Field(
        min_length=1,
        description="Identifier of a supplied evidence item supporting the answer.",
    )
    supporting_text: str = Field(
        min_length=1,
        description="Text from supplied evidence that supports the answer.",
    )


class GeneratedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    answer: str = Field(
        min_length=1,
        description="Answer supported by the supplied evidence, or an abstention.",
    )
    insufficient_evidence: StrictBool = Field(
        description="Whether supplied evidence is insufficient to answer the question.",
    )
    citations: list[GeneratedCitation] = Field(
        description="Unverified references to supplied evidence supporting the answer.",
    )


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=4000)
    retrieval_mode: Literal[
        "vector",
        "keyword",
        "hybrid",
        "hybrid_reranked",
    ] = "vector"
    top_k: int = Field(default=5, ge=1, le=50)
    document_ids: list[UUID] | None = None

    @field_validator("question")
    @classmethod
    def question_must_contain_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must not be empty")
        return value.strip()


class RetrievalMetadata(BaseModel):
    retrieval_mode: Literal[
        "vector",
        "keyword",
        "hybrid",
        "hybrid_reranked",
    ]
    top_k: int
    model_name: str
    model_revision: str
    reranker_status: Literal[
        "success",
        "fallback",
        "disabled",
        "not_run",
    ] | None
    retrieved_count: int
    included_evidence_count: int
    excluded_evidence_count: int
    context_token_count: int
    context_token_budget: int


class GenerationMetadata(BaseModel):
    model_name: str
    prompt_version: str
    status: Literal["completed", "skipped"]


class AskResponse(BaseModel):
    answer: str
    insufficient_evidence: bool
    provisional_citations: list[GeneratedCitation]
    retrieval: RetrievalMetadata
    generation: GenerationMetadata
