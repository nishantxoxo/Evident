from uuid import UUID

import pytest

from app.schemas.answers import GeneratedAnswer, GeneratedCitation
from app.services.citations.validator import (
    CitationValidationError,
    CitationValidator,
)
from app.services.generation.context import ContextEvidence, EvidenceSource


DOCUMENT_ID = UUID(int=100)
CHUNK_ID = UUID(int=200)
OTHER_DOCUMENT_ID = UUID(int=101)
OTHER_CHUNK_ID = UUID(int=201)


def evidence(
    evidence_id: str = "E1",
    text: str = "The source states that evidence is important.",
    *,
    document_id: UUID = DOCUMENT_ID,
    chunk_id: UUID = CHUNK_ID,
    filename: str = "source.pdf",
    page_start: int | None = 2,
    page_end: int | None = 3,
) -> ContextEvidence:
    return ContextEvidence(
        evidence_id=evidence_id,
        retrieval_rank=1,
        source=EvidenceSource(
            chunk_id=chunk_id,
            document_id=document_id,
            filename=filename,
            chunk_index=4,
            page_start=page_start,
            page_end=page_end,
            char_start=10,
            char_end=60,
            section_path=None,
        ),
        text=text,
        token_count=12,
    )


def answer(
    citations: list[GeneratedCitation] | None = None,
    *,
    insufficient_evidence: bool = False,
) -> GeneratedAnswer:
    return GeneratedAnswer(
        answer="A generated answer.",
        insufficient_evidence=insufficient_evidence,
        citations=citations or [],
    )


def citation(
    evidence_id: str = "E1",
    supporting_text: str = "evidence is important",
) -> GeneratedCitation:
    return GeneratedCitation(
        evidence_id=evidence_id,
        supporting_text=supporting_text,
    )


def test_valid_citation_resolves_trusted_server_source_metadata() -> None:
    result = CitationValidator().validate(
        answer([citation()]),
        {"E1": evidence()},
    )

    assert result.status == "verified"
    assert len(result.citations) == 1
    verified = result.citations[0]
    assert verified.evidence_id == "E1"
    assert verified.supporting_text == "evidence is important"
    assert verified.document_id == DOCUMENT_ID
    assert verified.filename == "source.pdf"
    assert verified.chunk_id == CHUNK_ID
    assert (verified.page_start, verified.page_end) == (2, 3)


def test_exact_quotation_match_is_accepted() -> None:
    result = CitationValidator().validate(
        answer([citation(supporting_text="The source states")]),
        {"E1": evidence()},
    )

    assert result.citations[0].supporting_text == "The source states"


def test_whitespace_normalized_match_preserves_original_quote() -> None:
    original_quote = "  evidence is  \n\timportant  "
    result = CitationValidator().validate(
        answer([citation(supporting_text=original_quote)]),
        {"E1": evidence()},
    )

    assert result.citations[0].supporting_text == original_quote


@pytest.mark.parametrize(
    ("model_answer", "evidence_by_id", "expected_reason"),
    [
        (
            answer([citation(evidence_id="E9")]),
            {"E1": evidence()},
            "unknown_evidence_id",
        ),
        (
            answer([citation(supporting_text="Evidence Is Important")]),
            {"E1": evidence()},
            "quotation_mismatch",
        ),
        (
            answer(
                [
                    citation(),
                    citation(supporting_text="The source states"),
                ]
            ),
            {"E1": evidence()},
            "duplicate_evidence_reference",
        ),
        (
            answer([]),
            {"E1": evidence()},
            "missing_citations",
        ),
    ],
)
def test_invalid_citation_sets_fail_closed(
    model_answer: GeneratedAnswer,
    evidence_by_id: dict[str, ContextEvidence],
    expected_reason: str,
) -> None:
    with pytest.raises(CitationValidationError) as error:
        CitationValidator().validate(model_answer, evidence_by_id)

    assert error.value.reason == expected_reason


def test_empty_or_whitespace_only_supporting_text_is_rejected() -> None:
    invalid_citation = GeneratedCitation.model_construct(
        evidence_id="E1",
        supporting_text=" \n\t ",
    )

    with pytest.raises(CitationValidationError) as error:
        CitationValidator().validate(
            answer([invalid_citation]),
            {"E1": evidence()},
        )

    assert error.value.reason == "empty_supporting_text"


def test_multiple_evidence_records_resolve_independently() -> None:
    records = {
        "E1": evidence(),
        "E2": evidence(
            "E2",
            "The second document supports another point.",
            document_id=OTHER_DOCUMENT_ID,
            chunk_id=OTHER_CHUNK_ID,
            filename="second.pdf",
        ),
    }

    result = CitationValidator().validate(
        answer(
            [
                citation(supporting_text="evidence is important"),
                citation("E2", "supports another point"),
            ]
        ),
        records,
    )

    assert [item.evidence_id for item in result.citations] == ["E1", "E2"]
    assert [item.document_id for item in result.citations] == [
        DOCUMENT_ID,
        OTHER_DOCUMENT_ID,
    ]
    assert [item.filename for item in result.citations] == [
        "source.pdf",
        "second.pdf",
    ]


def test_missing_page_metadata_is_preserved_as_missing() -> None:
    result = CitationValidator().validate(
        answer([citation()]),
        {"E1": evidence(page_start=None, page_end=None)},
    )

    assert result.citations[0].page_start is None
    assert result.citations[0].page_end is None


def test_empty_citations_are_allowed_only_for_insufficient_evidence() -> None:
    result = CitationValidator().validate(
        answer([], insufficient_evidence=True),
        {},
    )

    assert result.citations == ()
    assert result.status == "not_applicable"


def test_insufficient_evidence_can_return_no_citations() -> None:
    result = CitationValidator().validate(
        answer([], insufficient_evidence=True),
        {"E1": evidence()},
    )

    assert result.citations == ()
    assert result.status == "not_applicable"


def test_model_source_metadata_cannot_override_trusted_evidence() -> None:
    untrusted = citation()
    untrusted.__dict__["filename"] = "attacker-controlled.pdf"
    untrusted.__dict__["document_id"] = UUID(int=999)
    untrusted.__dict__["chunk_id"] = UUID(int=998)

    result = CitationValidator().validate(
        answer([untrusted]),
        {"E1": evidence()},
    )

    verified = result.citations[0]
    assert verified.filename == "source.pdf"
    assert verified.document_id == DOCUMENT_ID
    assert verified.chunk_id == CHUNK_ID
