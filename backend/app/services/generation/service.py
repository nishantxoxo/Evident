from dataclasses import dataclass
import time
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
from app.services.citations.validator import CitationValidator
from app.services.generation.context import ContextEvidence, EvidenceContextBuilder
from app.services.generation.prompt_manager import PromptManager
from app.services.generation.provider import (
    ProviderOutputError,
    StructuredGenerationProvider,
    StructuredGenerationWithMetadataProvider,
)
from app.services.retrieval.search_service import SearchService


SessionFactory = async_sessionmaker[AsyncSession]


@dataclass(frozen=True)
class AnswerGenerationResult:
    response: AskResponse
    evidence_by_id: Mapping[str, ContextEvidence]


class AnswerGenerationService:
    def __init__(
        self,
        settings: Settings,
        session_factory: SessionFactory,
        search_service: SearchService,
        context_builder: EvidenceContextBuilder,
        prompt_manager: PromptManager,
        provider: StructuredGenerationProvider,
        citation_validator: CitationValidator,
    ) -> None:
        self.settings = settings
        self.session_factory = session_factory
        self.search_service = search_service
        self.context_builder = context_builder
        self.prompt_manager = prompt_manager
        self.provider = provider
        self.citation_validator = citation_validator

    async def answer(
        self,
        workspace_id: UUID,
        request: AskRequest,
    ) -> AnswerGenerationResult:
        request_started = time.perf_counter()
        search_request = SemanticSearchRequest(
            query=request.question,
            retrieval_mode=request.retrieval_mode,
            top_k=request.top_k,
            document_ids=request.document_ids,
        )
        retrieval_started = time.perf_counter()
        async with self.session_factory() as session:
            search_response = await self.search_service.search(
                session,
                workspace_id,
                search_request,
            )
        retrieval_latency_ms = (
            time.perf_counter() - retrieval_started
        ) * 1000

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
            latency_ms=retrieval_latency_ms,
        )
        generation_metadata = GenerationMetadata(
            model_name=self.settings.gemini_model_name,
            prompt_version=self.prompt_manager.version,
            status="skipped",
        )

        if not context.evidence:
            abstention = GeneratedAnswer(
                answer=(
                    "No usable document evidence was retrieved, so I cannot "
                    "answer this question."
                ),
                insufficient_evidence=True,
                citations=[],
            )
            citation_result = self.citation_validator.validate(
                abstention,
                context.evidence_by_id,
            )
            return AnswerGenerationResult(
                response=AskResponse(
                    answer=abstention.answer,
                    insufficient_evidence=True,
                    verified_citations=list(citation_result.citations),
                    citation_validation_status=citation_result.status,
                    retrieval=retrieval_metadata,
                    generation=generation_metadata,
                    total_latency_ms=(
                        time.perf_counter() - request_started
                    ) * 1000,
                ),
                evidence_by_id=context.evidence_by_id,
            )

        rendered_prompts = self.prompt_manager.render(
            question=request.question,
            evidence=context.context_text,
        )
        generation_started = time.perf_counter()
        try:
            if isinstance(
                self.provider,
                StructuredGenerationWithMetadataProvider,
            ):
                generation_result = (
                    await self.provider.generate_structured_with_metadata(
                        rendered_prompts.system_prompt,
                        rendered_prompts.user_prompt,
                        GeneratedAnswer,
                    )
                )
                generated = generation_result.output
                input_tokens = generation_result.input_tokens
                output_tokens = generation_result.output_tokens
            else:
                generated = await self.provider.generate_structured(
                    rendered_prompts.system_prompt,
                    rendered_prompts.user_prompt,
                    GeneratedAnswer,
                )
                input_tokens = None
                output_tokens = None
        finally:
            generation_latency_ms = (
                time.perf_counter() - generation_started
            ) * 1000
        try:
            generated_answer = GeneratedAnswer.model_validate(generated)
        except (ValidationError, TypeError, ValueError) as exc:
            raise ProviderOutputError(
                "Generation provider returned an invalid answer"
            ) from exc
        citation_result = self.citation_validator.validate(
            generated_answer,
            context.evidence_by_id,
        )

        generation_metadata = generation_metadata.model_copy(
            update={
                "prompt_version": rendered_prompts.version,
                "status": "completed",
                "latency_ms": generation_latency_ms,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            }
        )
        return AnswerGenerationResult(
            response=AskResponse(
                answer=generated_answer.answer,
                insufficient_evidence=generated_answer.insufficient_evidence,
                verified_citations=list(citation_result.citations),
                citation_validation_status=citation_result.status,
                retrieval=retrieval_metadata,
                generation=generation_metadata,
                total_latency_ms=(
                    time.perf_counter() - request_started
                ) * 1000,
            ),
            evidence_by_id=context.evidence_by_id,
        )
