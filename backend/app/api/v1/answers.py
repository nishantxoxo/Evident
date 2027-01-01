from functools import lru_cache
import uuid

from fastapi import APIRouter, Depends, HTTPException

from app.core.config import Settings, get_settings
from app.db.session import AsyncSessionLocal
from app.schemas.answers import AskRequest, AskResponse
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
        return result.response
    except ProviderConfigurationError as exc:
        raise HTTPException(
            status_code=503,
            detail="Answer generation is not configured",
        ) from exc
    except ProviderTimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="Answer generation timed out",
        ) from exc
    except ProviderRateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail="Answer generation is rate limited; try again later",
        ) from exc
    except ProviderOutputError as exc:
        raise HTTPException(
            status_code=502,
            detail="Answer provider returned an invalid response",
        ) from exc
    except ProviderError as exc:
        raise HTTPException(
            status_code=502,
            detail="Answer provider failed",
        ) from exc
