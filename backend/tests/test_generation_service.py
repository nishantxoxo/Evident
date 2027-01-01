from unittest.mock import AsyncMock
from uuid import UUID

import pytest
from fastapi import HTTPException

from app.core.config import Settings
from app.schemas.answers import AskRequest, GeneratedAnswer, GeneratedCitation
from app.schemas.search import SemanticSearchResponse, SemanticSearchResult
from app.services.citations.validator import (
    CitationValidationError,
    CitationValidator,
)
from app.services.generation.provider import StructuredGenerationResult
from app.services.generation.context import EvidenceContextBuilder
from app.services.generation.prompt_manager import PromptManager
from app.services.generation.provider import ProviderOutputError
from app.services.generation.service import AnswerGenerationService


WORKSPACE_ID = UUID(int=100)
DOCUMENT_ID = UUID(int=200)
CHUNK_ID = UUID(int=300)


def search_result(content: str = "A passage about document processing.") -> SemanticSearchResult:
    return SemanticSearchResult(
        document_id=DOCUMENT_ID,
        chunk_id=CHUNK_ID,
        filename="processing.pdf",
        chunk_index=4,
        content=content,
        page_start=2,
        page_end=3,
        char_start=10,
        char_end=10 + len(content),
        section_path="Processing",
        similarity_score=0.91,
        model_name="test-embedding",
        model_revision="embedding-revision",
        final_rank=1,
        retrieval_mode="hybrid",
    )


class FakeSession:
    def __init__(self) -> None:
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args: object) -> None:
        assert len(args) == 3
        self.closed = True


class FakeSessionFactory:
    def __init__(self) -> None:
        self.session = FakeSession()

    def __call__(self) -> FakeSession:
        return self.session


class FakeSearchService:
    def __init__(self, response: SemanticSearchResponse) -> None:
        self.response = response
        self.calls: list[tuple[object, UUID, object]] = []

    async def search(self, session, workspace_id: UUID, request):
        self.calls.append((session, workspace_id, request))
        return self.response


class FakeProvider:
    def __init__(self, response: object = None, session: FakeSession | None = None) -> None:
        self.response = response or GeneratedAnswer(
            answer="The document is processed into searchable chunks.",
            insufficient_evidence=False,
            citations=[
                GeneratedCitation(
                    evidence_id="E1",
                    supporting_text="A passage about document processing.",
                )
            ],
        )
        self.session = session
        self.calls: list[tuple[str, str, type]] = []
        self.plain_calls: list[tuple[str, str]] = []

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        output_schema: type,
    ):
        if self.session is not None:
            assert self.session.closed
        self.calls.append((system_prompt, user_prompt, output_schema))
        return self.response

    async def generate(self, _system_prompt: str, _user_prompt: str) -> str:
        self.plain_calls.append((_system_prompt, _user_prompt))
        return "unused"


def search_response(
    results: list[SemanticSearchResult] | None = None,
) -> SemanticSearchResponse:
    return SemanticSearchResponse(
        results=results or [],
        query="How are documents processed?",
        top_k=5,
        model_name="test-embedding",
        model_revision="embedding-revision",
        reranker_status="success",
    )


def create_service(
    *,
    results: list[SemanticSearchResult] | None = None,
    provider: FakeProvider | None = None,
    search_error: Exception | None = None,
    context_token_budget: int = 6000,
):
    settings = Settings(
        _env_file=None,
        generation_context_token_budget=context_token_budget,
    )
    session_factory = FakeSessionFactory()
    search_service = FakeSearchService(search_response(results))
    if search_error is not None:
        search_service.search = AsyncMock(side_effect=search_error)
    fake_provider = provider or FakeProvider(session=session_factory.session)
    service = AnswerGenerationService(
        settings=settings,
        session_factory=session_factory,
        search_service=search_service,
        context_builder=EvidenceContextBuilder(settings),
        prompt_manager=PromptManager(),
        provider=fake_provider,
        citation_validator=CitationValidator(),
    )
    return service, session_factory, search_service, fake_provider


@pytest.mark.asyncio
async def test_successful_pipeline_closes_database_before_provider_call() -> None:
    service, session_factory, search_service, provider = create_service(
        results=[search_result()]
    )

    response = await service.answer(
        WORKSPACE_ID,
        AskRequest(
            question="How are documents processed?",
            retrieval_mode="hybrid",
            top_k=5,
        ),
    )

    assert session_factory.session.closed
    assert len(provider.calls) == 1
    system_prompt, user_prompt, schema = provider.calls[0]
    assert "supplied document evidence" in system_prompt
    assert "How are documents processed?" in user_prompt
    assert "A passage about document processing." in user_prompt
    assert schema is GeneratedAnswer
    assert search_service.calls[0][0] is session_factory.session
    assert response.response.answer == "The document is processed into searchable chunks."
    assert response.response.verified_citations[0].evidence_id == "E1"
    assert response.response.citation_validation_status == "verified"
    assert response.response.verified_citations[0].chunk_id == CHUNK_ID
    assert response.response.verified_citations[0].document_id == DOCUMENT_ID
    assert response.evidence_by_id["E1"].source.chunk_id == CHUNK_ID
    assert response.evidence_by_id["E1"].source.document_id == DOCUMENT_ID
    assert response.response.retrieval.included_evidence_count == 1
    assert response.response.retrieval.retrieved_count == 1
    assert response.response.generation.status == "completed"
    assert response.response.generation.prompt_version == "v1"
    assert response.response.retrieval.latency_ms >= 0
    assert response.response.generation.latency_ms is not None
    assert response.response.generation.input_tokens is None
    assert response.response.generation.output_tokens is None
    assert response.response.total_latency_ms >= (
        response.response.retrieval.latency_ms
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "results",
    [
        [],
        [search_result("")],
    ],
)
async def test_no_usable_evidence_abstains_without_provider_call(results) -> None:
    service, _, _, provider = create_service(results=results)

    response = await service.answer(
        WORKSPACE_ID,
        AskRequest(question="What happened?"),
    )

    assert response.response.insufficient_evidence is True
    assert response.response.verified_citations == []
    assert response.response.citation_validation_status == "not_applicable"
    assert response.response.generation.status == "skipped"
    assert response.response.generation.latency_ms is None
    assert provider.calls == []


@pytest.mark.asyncio
async def test_context_budget_exhaustion_abstains_without_provider_call() -> None:
    service, _, _, provider = create_service(
        results=[search_result("Large passage. " * 100)],
        context_token_budget=1,
    )

    result = await service.answer(
        WORKSPACE_ID,
        AskRequest(question="What happened?"),
    )

    assert result.response.insufficient_evidence is True
    assert result.response.retrieval.included_evidence_count == 0
    assert result.response.retrieval.excluded_evidence_count == 1
    assert result.response.generation.status == "skipped"
    assert provider.calls == []


@pytest.mark.asyncio
async def test_retrieval_mode_top_k_and_document_filters_are_forwarded() -> None:
    document_ids = [DOCUMENT_ID]
    service, _, search_service, _ = create_service(results=[search_result()])

    await service.answer(
        WORKSPACE_ID,
        AskRequest(
            question="Filtered question",
            retrieval_mode="hybrid_reranked",
            top_k=3,
            document_ids=document_ids,
        ),
    )

    request = search_service.calls[0][2]
    assert request.query == "Filtered question"
    assert request.retrieval_mode == "hybrid_reranked"
    assert request.top_k == 3
    assert request.document_ids == document_ids


@pytest.mark.asyncio
async def test_retrieval_workspace_and_document_errors_are_propagated() -> None:
    not_found = HTTPException(status_code=404, detail="Workspace not found")
    service, session_factory, _, provider = create_service(
        search_error=not_found
    )

    with pytest.raises(HTTPException) as error:
        await service.answer(
            WORKSPACE_ID,
            AskRequest(
                question="Question",
                document_ids=[DOCUMENT_ID],
            ),
        )

    assert error.value is not_found
    assert session_factory.session.closed
    assert provider.calls == []


@pytest.mark.asyncio
async def test_invalid_provider_output_is_rejected() -> None:
    provider = FakeProvider(response={"answer": "Missing required fields"})
    service, _, _, _ = create_service(
        results=[search_result()],
        provider=provider,
    )

    with pytest.raises(ProviderOutputError, match="invalid answer"):
        await service.answer(
            WORKSPACE_ID,
            AskRequest(question="Question"),
        )


@pytest.mark.asyncio
async def test_model_citations_are_returned_only_after_validation() -> None:
    generated = GeneratedAnswer(
        answer="Supported response.",
        insufficient_evidence=False,
        citations=[
            GeneratedCitation(
                evidence_id="E1",
                supporting_text="A passage about document processing.",
            )
        ],
    )
    service, _, _, _ = create_service(
        results=[search_result()],
        provider=FakeProvider(response=generated),
    )

    response = await service.answer(
        WORKSPACE_ID,
        AskRequest(question="Question"),
    )

    assert len(response.response.verified_citations) == 1
    assert response.response.verified_citations[0].supporting_text == (
        generated.citations[0].supporting_text
    )
    assert response.response.verified_citations[0].chunk_id == CHUNK_ID
    assert response.evidence_by_id["E1"].source.chunk_id == CHUNK_ID
    assert set(response.response.verified_citations[0].model_dump()) == {
        "evidence_id",
        "supporting_text",
        "document_id",
        "filename",
        "chunk_id",
        "page_start",
        "page_end",
    }


@pytest.mark.asyncio
async def test_provider_usage_metadata_is_propagated_without_estimation() -> None:
    class ProviderWithUsage(FakeProvider):
        async def generate_structured_with_metadata(
            self,
            system_prompt: str,
            user_prompt: str,
            output_schema: type,
        ) -> StructuredGenerationResult:
            output = await self.generate_structured(
                system_prompt,
                user_prompt,
                output_schema,
            )
            return StructuredGenerationResult(
                output=output,
                input_tokens=31,
                output_tokens=12,
            )

    service, _, _, _ = create_service(
        results=[search_result()],
        provider=ProviderWithUsage(),
    )

    response = await service.answer(
        WORKSPACE_ID,
        AskRequest(question="Question"),
    )

    assert response.response.generation.input_tokens == 31
    assert response.response.generation.output_tokens == 12


@pytest.mark.asyncio
async def test_invalid_model_quotation_fails_generation_without_returning_answer() -> None:
    generated = GeneratedAnswer(
        answer="This answer will not be returned.",
        insufficient_evidence=False,
        citations=[
            GeneratedCitation(
                evidence_id="E1",
                supporting_text="A fabricated quotation.",
            )
        ],
    )
    service, _, _, _ = create_service(
        results=[search_result()],
        provider=FakeProvider(response=generated),
    )

    with pytest.raises(CitationValidationError) as error:
        await service.answer(
            WORKSPACE_ID,
            AskRequest(question="Question"),
        )

    assert error.value.reason == "quotation_mismatch"


def test_ask_request_validates_question_mode_top_k_and_document_ids() -> None:
    with pytest.raises(ValueError):
        AskRequest(question="   ")
    with pytest.raises(ValueError):
        AskRequest(question="Question", retrieval_mode="unknown")
    with pytest.raises(ValueError):
        AskRequest(question="Question", top_k=0)
    with pytest.raises(ValueError):
        AskRequest(question="Question", document_ids=["not-a-uuid"])
