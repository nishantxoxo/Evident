from functools import lru_cache
import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException

from app.core.config import Settings, get_settings
from app.db.session import AsyncSessionLocal
from app.schemas.answers import AskRequest, AskResponse
from app.services.citations.validator import (
    CitationValidationError,
    CitationValidationReason,
    CitationValidator,
)
from app.services.generation.context import EvidenceContextBuilder
from app.services.generation.gemini_provider import GeminiProvider
from app.services.generation.prompt_manager import PromptManager
from app.services.generation.provider import (
    ProviderConfigurationError,
    ProviderError,
    ProviderOutputError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from app.services.generation.service import AnswerGenerationService
from app.services.retrieval.search_service import SearchService


router = APIRouter(tags=["answer-generation"])
logger = logging.getLogger(__name__)


def _log_failure(
    category: str,
    settings: Settings,
    request: AskRequest,
    service: AnswerGenerationService,
    citation_reason: CitationValidationReason | None = None,
) -> None:
    prompt_manager = getattr(service, "prompt_manager", None)
    message = "answer_generation_failed failure_category=%s"
    log_args = (category,)
    if citation_reason is not None:
        message += " citation_reason=%s"
        log_args += (citation_reason,)
    logger.warning(
        message,
        *log_args,
        extra={
            "failure_category": category,
            "model_name": settings.gemini_model_name,
            "prompt_version": getattr(prompt_manager, "version", None),
            "retrieval_mode": request.retrieval_mode,
        },
    )


@lru_cache(maxsize=1)
def get_answer_generation_service() -> AnswerGenerationService:
    settings = get_settings()
    return AnswerGenerationService(
        settings=settings,
        session_factory=AsyncSessionLocal,
        search_service=SearchService(settings),
        context_builder=EvidenceContextBuilder(settings),
        prompt_manager=PromptManager(),
        provider=GeminiProvider(settings),
        citation_validator=CitationValidator(),
    )


@router.post(
    "/workspaces/{workspace_id}/answers",
    response_model=AskResponse,
    summary="Answer a question using workspace document evidence",
    description=(
        "Local/development use only. This endpoint has no caller authentication "
        "or workspace authorization; do not expose it publicly."
    ),
)
async def ask_workspace(
    workspace_id: uuid.UUID,
    request: AskRequest,
    settings: Settings = Depends(get_settings),
    service: AnswerGenerationService = Depends(get_answer_generation_service),
) -> AskResponse:
    if settings.environment.strip().lower() not in {"local", "development"}:
        raise HTTPException(
            status_code=404,
            detail="Answer generation is available only in local development",
        )

    try:
        result = await service.answer(workspace_id, request)
        response = result.response
        logger.info(
            "answer_generation_completed",
            extra={
                "success_category": (
                    "insufficient_evidence"
                    if response.insufficient_evidence
                    else "answered"
                ),
                "model_name": response.generation.model_name,
                "prompt_version": response.generation.prompt_version,
                "retrieval_mode": response.retrieval.retrieval_mode,
                "retrieval_latency_ms": response.retrieval.latency_ms,
                "generation_latency_ms": response.generation.latency_ms,
                "total_latency_ms": response.total_latency_ms,
                "input_tokens": response.generation.input_tokens,
                "output_tokens": response.generation.output_tokens,
            },
        )
        return response
    except ProviderConfigurationError as exc:
        _log_failure("missing_credentials", settings, request, service)
        raise HTTPException(
            status_code=503,
            detail="Answer generation is not configured",
        ) from exc
    except CitationValidationError as exc:
        _log_failure(
            "citation_validation",
            settings,
            request,
            service,
            citation_reason=exc.reason,
        )
        raise HTTPException(
            status_code=502,
            detail="Answer citations could not be validated",
        ) from exc
    except ProviderTimeoutError as exc:
        _log_failure("provider_timeout", settings, request, service)
        raise HTTPException(
            status_code=504,
            detail="Answer generation timed out",
        ) from exc
    except ProviderRateLimitError as exc:
        _log_failure("provider_rate_limit", settings, request, service)
        raise HTTPException(
            status_code=429,
            detail="Answer generation is rate limited; try again later",
        ) from exc
    except ProviderOutputError as exc:
        _log_failure("invalid_structured_output", settings, request, service)
        raise HTTPException(
            status_code=502,
            detail="Answer provider returned an invalid response",
        ) from exc
    except ProviderError as exc:
        _log_failure("provider_failure", settings, request, service)
        raise HTTPException(
            status_code=502,
            detail="Answer provider failed",
        ) from exc
    except HTTPException as exc:
        category = (
            "workspace_or_document_not_found"
            if exc.status_code == 404
            else "retrieval_http_error"
        )
        _log_failure(category, settings, request, service)
        raise
