from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator


class GeneratedCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(
        min_length=1,
        description="Identifier of a supplied evidence item supporting the answer.",
    )
    supporting_text: str = Field(
        min_length=1,
        description="Text from supplied evidence that supports the answer.",
    )

    @field_validator("evidence_id", "supporting_text")
    @classmethod
    def citation_text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Citation text must not be blank")
        return value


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
    latency_ms: float = Field(ge=0)


class GenerationMetadata(BaseModel):
    model_name: str
    prompt_version: str
    status: Literal["completed", "skipped"]
    latency_ms: float | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


class VerifiedCitation(BaseModel):
    evidence_id: str = Field(
        description="Server-assigned evidence identifier for the validated source.",
    )
    supporting_text: str = Field(
        description=(
            "Original model quotation validated as a literal passage from evidence; "
            "this does not establish semantic entailment."
        ),
    )
    document_id: UUID
    filename: str
    chunk_id: UUID
    page_start: int | None
    page_end: int | None


class AskResponse(BaseModel):
    answer: str
    insufficient_evidence: bool
    verified_citations: list[VerifiedCitation]
    citation_validation_status: Literal["verified", "not_applicable"]
    retrieval: RetrievalMetadata
    generation: GenerationMetadata
    total_latency_ms: float = Field(ge=0)
