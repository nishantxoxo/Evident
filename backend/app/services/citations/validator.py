from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from app.schemas.answers import GeneratedAnswer, VerifiedCitation
from app.services.generation.context import ContextEvidence


CitationValidationReason = Literal[
    "unknown_evidence_id",
    "empty_supporting_text",
    "quotation_mismatch",
    "duplicate_evidence_reference",
    "missing_citations",
]


class CitationValidationError(Exception):
    def __init__(
        self,
        reason: CitationValidationReason,
        citation_index: int | None = None,
    ) -> None:
        self.reason = reason
        self.citation_index = citation_index
        detail = f"Citation validation failed: {reason}"
        if citation_index is not None:
            detail += f" at citation {citation_index}"
        super().__init__(detail)


@dataclass(frozen=True)
class CitationValidationResult:
    citations: tuple[VerifiedCitation, ...]
    status: Literal["verified", "not_applicable"]


class CitationValidator:
    def validate(
        self,
        answer: GeneratedAnswer,
        evidence_by_id: Mapping[str, ContextEvidence],
    ) -> CitationValidationResult:
        if not answer.citations:
            if answer.insufficient_evidence:
                return CitationValidationResult((), "not_applicable")
            raise CitationValidationError("missing_citations")

        seen_evidence_ids: set[str] = set()
        verified: list[VerifiedCitation] = []
        for index, citation in enumerate(answer.citations, start=1):
            evidence_id = citation.evidence_id
            supporting_text = citation.supporting_text
            if not isinstance(supporting_text, str) or not supporting_text.strip():
                raise CitationValidationError("empty_supporting_text", index)
            if evidence_id not in evidence_by_id:
                raise CitationValidationError("unknown_evidence_id", index)
            if evidence_id in seen_evidence_ids:
                raise CitationValidationError(
                    "duplicate_evidence_reference",
                    index,
                )
            seen_evidence_ids.add(evidence_id)

            evidence = evidence_by_id[evidence_id]
            if not self._quote_matches(supporting_text, evidence.text):
                raise CitationValidationError("quotation_mismatch", index)

            source = evidence.source
            verified.append(
                VerifiedCitation(
                    evidence_id=evidence_id,
                    supporting_text=supporting_text,
                    document_id=source.document_id,
                    filename=source.filename,
                    chunk_id=source.chunk_id,
                    page_start=source.page_start,
                    page_end=source.page_end,
                )
            )

        return CitationValidationResult(tuple(verified), "verified")

    @staticmethod
    def _quote_matches(quote: str, passage: str) -> bool:
        if quote in passage:
            return True
        return CitationValidator._normalize_whitespace(quote) in (
            CitationValidator._normalize_whitespace(passage)
        )

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        return " ".join(text.split())
