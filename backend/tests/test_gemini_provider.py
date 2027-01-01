from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from google.genai.errors import APIError, ClientError
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError

from app.core.config import Settings
from app.schemas.answers import GeneratedAnswer, GeneratedCitation
from app.services.generation import gemini_provider
from app.services.generation.gemini_provider import GeminiProvider
from app.services.generation.provider import (
    GenerationProvider,
    ProviderConfigurationError,
    ProviderError,
    ProviderOutputError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    StructuredGenerationWithMetadataProvider,
    StructuredGenerationProvider,
)


def settings(**overrides: object) -> Settings:
    values = {"gemini_api_key": "test-key", **overrides}
    return Settings(_env_file=None, **values)


class FakeModel:
    def __init__(
        self,
        response: object = None,
        error: Exception | None = None,
    ) -> None:
        self.response = response or SimpleNamespace(content="generated text")
        self.error = error
        self.ainvoke = AsyncMock(side_effect=self._ainvoke)
        self.with_structured_output = Mock(return_value=self)
        self.received_messages = None

    async def _ainvoke(self, messages: list[object]) -> object:
        self.received_messages = messages
        if self.error is not None:
            raise self.error
        return self.response


@pytest.mark.asyncio
async def test_model_is_initialized_lazily_and_reused(monkeypatch) -> None:
    model = FakeModel()
    constructor = Mock(return_value=model)
    monkeypatch.setattr(gemini_provider, "ChatGoogleGenerativeAI", constructor)
    provider = GeminiProvider(settings())

    assert constructor.call_count == 0
    assert await provider.generate("system", "first question") == "generated text"
    assert await provider.generate("system", "second question") == "generated text"

    constructor.assert_called_once()
    assert model.ainvoke.await_count == 2


@pytest.mark.asyncio
async def test_model_configuration_and_prompt_are_forwarded(monkeypatch) -> None:
    model = FakeModel()
    constructor = Mock(return_value=model)
    monkeypatch.setattr(gemini_provider, "ChatGoogleGenerativeAI", constructor)
    provider = GeminiProvider(
        settings(
            gemini_model_name="configured-flash",
            gemini_temperature=0.4,
            gemini_max_output_tokens=2048,
            gemini_timeout_seconds=45.0,
        )
    )

    await provider.generate("system instructions", "user question")

    constructor.assert_called_once_with(
        model="configured-flash",
        temperature=0.4,
        max_tokens=2048,
        request_timeout=45.0,
        api_key="test-key",
    )
    assert isinstance(model.received_messages[0], SystemMessage)
    assert model.received_messages[0].content == "system instructions"
    assert isinstance(model.received_messages[1], HumanMessage)
    assert model.received_messages[1].content == "user question"
    model.ainvoke.assert_awaited_once()


@pytest.mark.asyncio
async def test_response_text_is_returned_and_text_blocks_are_joined(monkeypatch) -> None:
    model = FakeModel(
        response=SimpleNamespace(
            content=[{"text": "first"}, {"text": "second"}]
        )
    )
    monkeypatch.setattr(
        gemini_provider,
        "ChatGoogleGenerativeAI",
        Mock(return_value=model),
    )

    assert (
        await GeminiProvider(settings()).generate("system", "question")
        == "firstsecond"
    )


@pytest.mark.asyncio
async def test_missing_api_key_fails_before_model_initialization(monkeypatch) -> None:
    constructor = Mock()
    monkeypatch.setattr(gemini_provider, "ChatGoogleGenerativeAI", constructor)
    provider = GeminiProvider(settings(gemini_api_key="  "))

    with pytest.raises(ProviderConfigurationError, match="API key"):
        await provider.generate("system", "question")

    constructor.assert_not_called()


@pytest.mark.asyncio
async def test_timeout_is_translated(monkeypatch) -> None:
    model = FakeModel(error=TimeoutError("private transport detail"))
    monkeypatch.setattr(
        gemini_provider,
        "ChatGoogleGenerativeAI",
        Mock(return_value=model),
    )

    with pytest.raises(ProviderTimeoutError, match="timed out") as error:
        await GeminiProvider(settings()).generate("system", "question")

    assert isinstance(error.value.__cause__, TimeoutError)
    assert "private transport detail" not in str(error.value)


@pytest.mark.asyncio
async def test_http_timeout_is_translated(monkeypatch) -> None:
    model = FakeModel(error=httpx.ReadTimeout("transport detail"))
    monkeypatch.setattr(
        gemini_provider,
        "ChatGoogleGenerativeAI",
        Mock(return_value=model),
    )

    with pytest.raises(ProviderTimeoutError):
        await GeminiProvider(settings()).generate("system", "question")


@pytest.mark.asyncio
async def test_quota_error_wrapped_by_langchain_is_rate_limited(monkeypatch) -> None:
    client_error = ClientError(
        429,
        {"message": "quota exceeded", "status": "RESOURCE_EXHAUSTED"},
    )
    wrapped_error = ChatGoogleGenerativeAIError("request failed")
    wrapped_error.__cause__ = client_error
    model = FakeModel(error=wrapped_error)
    monkeypatch.setattr(
        gemini_provider,
        "ChatGoogleGenerativeAI",
        Mock(return_value=model),
    )

    with pytest.raises(ProviderRateLimitError, match="quota limit") as error:
        await GeminiProvider(settings()).generate("system", "question")

    assert error.value.__cause__ is wrapped_error


@pytest.mark.asyncio
async def test_direct_rate_limit_error_is_translated(monkeypatch) -> None:
    model = FakeModel(
        error=APIError(
            429,
            {"message": "rate limited", "status": "RESOURCE_EXHAUSTED"},
        )
    )
    monkeypatch.setattr(
        gemini_provider,
        "ChatGoogleGenerativeAI",
        Mock(return_value=model),
    )

    with pytest.raises(ProviderRateLimitError):
        await GeminiProvider(settings()).generate("system", "question")


@pytest.mark.asyncio
async def test_other_provider_error_is_translated_without_prompt_details(
    monkeypatch,
) -> None:
    model = FakeModel(error=ChatGoogleGenerativeAIError("provider internals"))
    monkeypatch.setattr(
        gemini_provider,
        "ChatGoogleGenerativeAI",
        Mock(return_value=model),
    )

    with pytest.raises(ProviderError, match="request failed") as error:
        await GeminiProvider(settings()).generate("secret prompt", "private query")

    assert "secret prompt" not in str(error.value)
    assert "private query" not in str(error.value)


@pytest.mark.asyncio
async def test_server_timeout_status_is_translated(monkeypatch) -> None:
    model = FakeModel(error=APIError(504, {"message": "gateway timeout"}))
    monkeypatch.setattr(
        gemini_provider,
        "ChatGoogleGenerativeAI",
        Mock(return_value=model),
    )

    with pytest.raises(ProviderTimeoutError):
        await GeminiProvider(settings()).generate("system", "question")


@pytest.mark.asyncio
async def test_structured_generation_uses_json_schema_and_returns_model(
    monkeypatch,
) -> None:
    expected = GeneratedAnswer(
        answer="The evidence supports this.",
        insufficient_evidence=False,
        citations=[
            GeneratedCitation(
                evidence_id="evidence-1",
                supporting_text="Supported statement.",
            )
        ],
    )
    model = FakeModel(response=expected)
    monkeypatch.setattr(
        gemini_provider,
        "ChatGoogleGenerativeAI",
        Mock(return_value=model),
    )
    provider = GeminiProvider(settings())

    answer = await provider.generate_structured(
        "System rules",
        "Question and evidence",
        GeneratedAnswer,
    )

    assert answer == expected
    assert isinstance(answer, GeneratedAnswer)
    model.with_structured_output.assert_called_once_with(
        GeneratedAnswer,
        method="json_schema",
    )
    model.ainvoke.assert_awaited_once()


@pytest.mark.asyncio
async def test_structured_generation_reports_provider_token_usage(
    monkeypatch,
) -> None:
    expected = GeneratedAnswer(
        answer="The evidence supports this.",
        insufficient_evidence=False,
        citations=[],
    )
    raw_message = SimpleNamespace(
        usage_metadata={
            "input_tokens": 23,
            "output_tokens": 9,
            "total_tokens": 32,
        }
    )
    model = FakeModel(
        response={
            "raw": raw_message,
            "parsed": expected,
            "parsing_error": None,
        }
    )
    monkeypatch.setattr(
        gemini_provider,
        "ChatGoogleGenerativeAI",
        Mock(return_value=model),
    )
    provider = GeminiProvider(settings())

    result = await provider.generate_structured_with_metadata(
        "System rules",
        "Question and evidence",
        GeneratedAnswer,
    )

    assert result.output == expected
    assert result.input_tokens == 23
    assert result.output_tokens == 9
    model.with_structured_output.assert_called_once_with(
        GeneratedAnswer,
        method="json_schema",
        include_raw=True,
    )
    metadata_contract: StructuredGenerationWithMetadataProvider = provider
    assert callable(metadata_contract.generate_structured_with_metadata)


@pytest.mark.asyncio
async def test_structured_generation_leaves_unreported_usage_missing(
    monkeypatch,
) -> None:
    expected = GeneratedAnswer(
        answer="No evidence is sufficient.",
        insufficient_evidence=True,
        citations=[],
    )
    model = FakeModel(
        response={
            "raw": SimpleNamespace(content="response without usage metadata"),
            "parsed": expected,
            "parsing_error": None,
        }
    )
    monkeypatch.setattr(
        gemini_provider,
        "ChatGoogleGenerativeAI",
        Mock(return_value=model),
    )

    result = await GeminiProvider(settings()).generate_structured_with_metadata(
        "system",
        "question",
        GeneratedAnswer,
    )

    assert result.input_tokens is None
    assert result.output_tokens is None


@pytest.mark.asyncio
async def test_structured_generation_validates_missing_fields(monkeypatch) -> None:
    model = FakeModel(
        response={
            "answer": "Incomplete response",
            "insufficient_evidence": False,
        }
    )
    monkeypatch.setattr(
        gemini_provider,
        "ChatGoogleGenerativeAI",
        Mock(return_value=model),
    )

    with pytest.raises(ProviderOutputError, match="requested schema"):
        await GeminiProvider(settings()).generate_structured(
            "system",
            "question",
            GeneratedAnswer,
        )


@pytest.mark.asyncio
async def test_structured_generation_validates_field_types(monkeypatch) -> None:
    model = FakeModel(
        response={
            "answer": "A response",
            "insufficient_evidence": "not-a-boolean",
            "citations": [],
        }
    )
    monkeypatch.setattr(
        gemini_provider,
        "ChatGoogleGenerativeAI",
        Mock(return_value=model),
    )

    with pytest.raises(ProviderOutputError):
        await GeminiProvider(settings()).generate_structured(
            "system",
            "question",
            GeneratedAnswer,
        )


@pytest.mark.asyncio
async def test_malformed_structured_output_is_translated(monkeypatch) -> None:
    model = FakeModel(response="not a structured answer")
    monkeypatch.setattr(
        gemini_provider,
        "ChatGoogleGenerativeAI",
        Mock(return_value=model),
    )

    with pytest.raises(ProviderOutputError):
        await GeminiProvider(settings()).generate_structured(
            "system",
            "question",
            GeneratedAnswer,
        )


@pytest.mark.asyncio
async def test_structured_response_allows_empty_citations(monkeypatch) -> None:
    expected = GeneratedAnswer(
        answer="The evidence does not establish an answer.",
        insufficient_evidence=True,
        citations=[],
    )
    model = FakeModel(response=expected)
    monkeypatch.setattr(
        gemini_provider,
        "ChatGoogleGenerativeAI",
        Mock(return_value=model),
    )

    answer = await GeminiProvider(settings()).generate_structured(
        "system",
        "question",
        GeneratedAnswer,
    )

    assert answer == expected
    assert answer.citations == []
    assert answer.insufficient_evidence is True


@pytest.mark.asyncio
async def test_structured_generation_translates_provider_failures(monkeypatch) -> None:
    model = FakeModel(error=ChatGoogleGenerativeAIError("provider internals"))
    monkeypatch.setattr(
        gemini_provider,
        "ChatGoogleGenerativeAI",
        Mock(return_value=model),
    )

    with pytest.raises(ProviderError, match="request failed"):
        await GeminiProvider(settings()).generate_structured(
            "system",
            "question",
            GeneratedAnswer,
        )


@pytest.mark.asyncio
async def test_gemini_provider_preserves_provider_protocol_compatibility(
    monkeypatch,
) -> None:
    model = FakeModel(response=SimpleNamespace(content="plain text"))
    monkeypatch.setattr(
        gemini_provider,
        "ChatGoogleGenerativeAI",
        Mock(return_value=model),
    )
    provider = GeminiProvider(settings())

    assert callable(provider.generate)
    assert callable(provider.generate_structured)
    legacy_contract: GenerationProvider = provider
    structured_contract: StructuredGenerationProvider = provider
    assert await legacy_contract.generate("system", "question") == "plain text"
    assert callable(structured_contract.generate_structured)
