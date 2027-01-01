from dataclasses import dataclass
from typing import Mapping
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.schemas.answers import (
    AskRequest,
    AskResponse,
    GeneratedAnswer,
    GenerationMetadata,
    RetrievalMetadata,
)
from app.schemas.search import SemanticSearchRequest
from app.services.generation.context import EvidenceContextBuilder, EvidenceSource
from app.services.generation.prompt_manager import PromptManager
from app.services.generation.provider import (
    ProviderOutputError,
    StructuredGenerationProvider,
)
from app.services.retrieval.search_service import SearchService


SessionFactory = async_sessionmaker[AsyncSession]


@dataclass(frozen=True)
class AnswerGenerationResult:
    response: AskResponse
    evidence_by_id: Mapping[str, EvidenceSource]


class AnswerGenerationService:
    def __init__(
        self,
        settings: Settings,
        session_factory: SessionFactory,
        search_service: SearchService,
        context_builder: EvidenceContextBuilder,
        prompt_manager: PromptManager,
        provider: StructuredGenerationProvider,
    ) -> None:
        self.settings = settings
        self.session_factory = session_factory
        self.search_service = search_service
        self.context_builder = context_builder
        self.prompt_manager = prompt_manager
        self.provider = provider

    async def answer(
        self,
        workspace_id: UUID,
        request: AskRequest,
    ) -> AnswerGenerationResult:
        search_request = SemanticSearchRequest(
            query=request.question,
            retrieval_mode=request.retrieval_mode,
            top_k=request.top_k,
            document_ids=request.document_ids,
        )
        async with self.session_factory() as session:
            search_response = await self.search_service.search(
                session,
                workspace_id,
                search_request,
            )

        context = self.context_builder.build(search_response.results)
        retrieval_metadata = RetrievalMetadata(
            retrieval_mode=request.retrieval_mode,
            top_k=request.top_k,
            model_name=search_response.model_name,
            model_revision=search_response.model_revision,
            reranker_status=search_response.reranker_status,
            retrieved_count=len(search_response.results),
            included_evidence_count=len(context.evidence),
            excluded_evidence_count=len(context.excluded),
            context_token_count=context.token_count,
            context_token_budget=context.token_budget,
        )
        generation_metadata = GenerationMetadata(
            model_name=self.settings.gemini_model_name,
            prompt_version=self.prompt_manager.version,
            status="skipped",
        )

        if not context.evidence:
            return AnswerGenerationResult(
                response=AskResponse(
                    answer=(
                        "No usable document evidence was retrieved, so I cannot "
                        "answer this question."
                    ),
                    insufficient_evidence=True,
                    provisional_citations=[],
                    retrieval=retrieval_metadata,
                    generation=generation_metadata,
                ),
                evidence_by_id=context.evidence_by_id,
            )

        rendered_prompts = self.prompt_manager.render(
            question=request.question,
            evidence=context.context_text,
        )
        generated = await self.provider.generate_structured(
            rendered_prompts.system_prompt,
            rendered_prompts.user_prompt,
            GeneratedAnswer,
        )
        try:
            generated_answer = GeneratedAnswer.model_validate(generated)
        except (ValidationError, TypeError, ValueError) as exc:
            raise ProviderOutputError(
                "Generation provider returned an invalid answer"
            ) from exc

        generation_metadata = generation_metadata.model_copy(
            update={
                "prompt_version": rendered_prompts.version,
                "status": "completed",
            }
        )
        return AnswerGenerationResult(
            response=AskResponse(
                answer=generated_answer.answer,
                insufficient_evidence=generated_answer.insufficient_evidence,
                provisional_citations=generated_answer.citations,
                retrieval=retrieval_metadata,
                generation=generation_metadata,
            ),
            evidence_by_id=context.evidence_by_id,
        )
