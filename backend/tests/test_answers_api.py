import uuid

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api.v1.answers import get_answer_generation_service
from app.core.config import Settings, get_settings
from app.schemas.answers import (
    AskRequest,
    AskResponse,
    GenerationMetadata,
    RetrievalMetadata,
    VerifiedCitation,
)
from app.services.generation.provider import (
    ProviderConfigurationError,
    ProviderError,
    ProviderOutputError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from app.services.citations.validator import CitationValidationError
from app.services.generation.service import AnswerGenerationResult


WORKSPACE_ID = uuid.UUID(int=900)
DOCUMENT_ID = uuid.UUID(int=901)


def answer_response() -> AskResponse:
    return AskResponse(
        answer="A supported answer.",
        insufficient_evidence=False,
        verified_citations=[
            VerifiedCitation(
                evidence_id="E1",
                supporting_text="The supplied passage.",
                document_id=DOCUMENT_ID,
                filename="trusted.pdf",
                chunk_id=uuid.UUID(int=902),
                page_start=1,
                page_end=1,
            )
        ],
        citation_validation_status="verified",
        retrieval=RetrievalMetadata(
            retrieval_mode="hybrid",
            top_k=3,
            model_name="embedding-model",
            model_revision="embedding-revision",
            reranker_status=None,
            retrieved_count=2,
            included_evidence_count=2,
            excluded_evidence_count=0,
            context_token_count=100,
            context_token_budget=6000,
            latency_ms=12.5,
        ),
        generation=GenerationMetadata(
            model_name="gemini-test",
            prompt_version="v1",
            status="completed",
            latency_ms=48.2,
            input_tokens=80,
            output_tokens=25,
        ),
        total_latency_ms=62.1,
    )


class FakeAnswerService:
    def __init__(self, response: AskResponse | None = None, error: Exception | None = None):
        self.response = response or answer_response()
        self.error = error
        self.calls: list[tuple[uuid.UUID, AskRequest]] = []

    async def answer(self, workspace_id: uuid.UUID, request: AskRequest):
        self.calls.append((workspace_id, request))
        if self.error is not None:
            raise self.error
        return AnswerGenerationResult(
            response=self.response,
            evidence_by_id={},
        )


def post_answer(
    client: TestClient,
    service: FakeAnswerService,
    *,
    environment: str = "development",
    body: dict | None = None,
):
    settings = Settings(_env_file=None, environment=environment)
    client.app.dependency_overrides[get_answer_generation_service] = lambda: service
    client.app.dependency_overrides[get_settings] = lambda: settings
    try:
        return client.post(
            f"/api/v1/workspaces/{WORKSPACE_ID}/answers",
            json=body
            or {
                "question": "How does the system work?",
                "retrieval_mode": "hybrid",
                "top_k": 3,
                "document_ids": [str(DOCUMENT_ID)],
            },
        )
    finally:
        client.app.dependency_overrides.pop(get_answer_generation_service, None)
        client.app.dependency_overrides.pop(get_settings, None)


def test_answer_endpoint_response_contract_and_dependency_injection(
    client: TestClient,
) -> None:
    service = FakeAnswerService()

    response = post_answer(client, service)

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {
        "answer",
        "insufficient_evidence",
        "verified_citations",
        "citation_validation_status",
        "retrieval",
        "generation",
        "total_latency_ms",
    }
    assert set(payload["verified_citations"][0]) == {
        "evidence_id",
        "supporting_text",
        "document_id",
        "filename",
        "chunk_id",
        "page_start",
        "page_end",
    }
    assert payload["verified_citations"][0]["filename"] == "trusted.pdf"
    assert payload["citation_validation_status"] == "verified"
    assert payload["retrieval"]["retrieval_mode"] == "hybrid"
    assert payload["retrieval"]["latency_ms"] == 12.5
    assert payload["generation"]["prompt_version"] == "v1"
    assert payload["generation"]["latency_ms"] == 48.2
    assert payload["generation"]["input_tokens"] == 80
    assert payload["generation"]["output_tokens"] == 25
    assert payload["total_latency_ms"] == 62.1
    assert service.calls[0][0] == WORKSPACE_ID
    assert service.calls[0][1].document_ids == [DOCUMENT_ID]


@pytest.mark.parametrize(
    ("exception", "status_code", "safe_detail", "secret"),
    [
        (
            ProviderConfigurationError("secret API key is missing"),
            503,
            "Answer generation is not configured",
            "secret API key",
        ),
        (
            ProviderTimeoutError("secret transport detail"),
            504,
            "Answer generation timed out",
            "secret transport detail",
        ),
        (
            ProviderRateLimitError("private quota response"),
            429,
            "Answer generation is rate limited; try again later",
            "private quota response",
        ),
        (
            ProviderOutputError("raw malformed completion"),
            502,
            "Answer provider returned an invalid response",
            "raw malformed completion",
        ),
        (
            ProviderError("provider payload contains document text"),
            502,
            "Answer provider failed",
            "document text",
        ),
        (
            CitationValidationError(
                "quotation_mismatch",
                citation_index=1,
            ),
            502,
            "Answer citations could not be validated",
            "sensitive quote contents",
        ),
    ],
)
def test_provider_errors_return_safe_http_responses(
    client: TestClient,
    caplog: pytest.LogCaptureFixture,
    exception: Exception,
    status_code: int,
    safe_detail: str,
    secret: str,
) -> None:
    response = post_answer(
        client,
        FakeAnswerService(error=exception),
    )

    assert response.status_code == status_code
    assert response.json() == {"detail": safe_detail}
    assert secret not in response.text
    assert secret not in caplog.text
    failure_records = [
        record
        for record in caplog.records
        if getattr(record, "failure_category", None) is not None
    ]
    assert failure_records
    for record in failure_records:
        expected_message = (
            f"answer_generation_failed failure_category={record.failure_category}"
        )
        if isinstance(exception, CitationValidationError):
            expected_message += f" citation_reason={exception.reason}"
        assert record.getMessage() == expected_message


@pytest.mark.parametrize(
    "error",
    [
        HTTPException(status_code=404, detail="Workspace not found"),
        HTTPException(
            status_code=404,
            detail="One or more documents are not available in this workspace",
        ),
    ],
)
def test_workspace_and_document_filter_errors_are_preserved(
    client: TestClient,
    error: HTTPException,
) -> None:
    response = post_answer(client, FakeAnswerService(error=error))

    assert response.status_code == 404
    assert response.json()["detail"] == error.detail


@pytest.mark.parametrize(
    "body",
    [
        {"question": "   "},
        {"question": "Question", "retrieval_mode": "unrecognized"},
        {"question": "Question", "top_k": 0},
        {"question": "Question", "document_ids": ["invalid-id"]},
        {"question": "Question", "unsupported": True},
    ],
)
def test_invalid_ask_requests_return_validation_errors(
    client: TestClient,
    body: dict,
) -> None:
    response = post_answer(
        client,
        FakeAnswerService(),
        body=body,
    )

    assert response.status_code == 422


def test_endpoint_is_hidden_outside_local_development(
    client: TestClient,
) -> None:
    service = FakeAnswerService()

    response = post_answer(
        client,
        service,
        environment="production",
    )

    assert response.status_code == 404
    assert service.calls == []
