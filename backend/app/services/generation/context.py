from dataclasses import dataclass
import json
from typing import Literal, Sequence
from uuid import UUID

from app.core.config import Settings
from app.schemas.search import SemanticSearchResult
from app.services.ingestion.chunking import TokenCounter


ExcludedEvidenceReason = Literal[
    "duplicate_chunk",
    "empty_passage",
    "passage_exceeds_budget",
    "token_budget",
]


@dataclass(frozen=True)
class EvidenceSource:
    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    page_start: int | None
    page_end: int | None
    char_start: int | None
    char_end: int | None
    section_path: str | None


@dataclass(frozen=True)
class ContextEvidence:
    evidence_id: str
    retrieval_rank: int
    source: EvidenceSource
    text: str
    token_count: int


@dataclass(frozen=True)
class ExcludedEvidence:
    retrieval_rank: int
    source: EvidenceSource
    reason: ExcludedEvidenceReason
    token_count: int | None


@dataclass(frozen=True)
class AssembledEvidenceContext:
    context_text: str
    evidence: tuple[ContextEvidence, ...]
    excluded: tuple[ExcludedEvidence, ...]
    token_count: int
    token_budget: int

    @property
    def evidence_by_id(self) -> dict[str, EvidenceSource]:
        return {item.evidence_id: item.source for item in self.evidence}


class EvidenceContextBuilder:
    def __init__(
        self,
        settings: Settings,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self.token_budget = settings.generation_context_token_budget
        self.token_counter = token_counter or TokenCounter()

    def build(
        self,
        results: Sequence[SemanticSearchResult],
    ) -> AssembledEvidenceContext:
        included: list[ContextEvidence] = []
        excluded: list[ExcludedEvidence] = []
        blocks: list[str] = []
        seen_chunk_ids: set[UUID] = set()

        for rank, result in enumerate(results, start=1):
            source = self._source(result)
            if result.chunk_id in seen_chunk_ids:
                excluded.append(
                    ExcludedEvidence(rank, source, "duplicate_chunk", None)
                )
                continue
            seen_chunk_ids.add(result.chunk_id)

            if not result.content:
                excluded.append(
                    ExcludedEvidence(rank, source, "empty_passage", 0)
                )
                continue

            item = ContextEvidence(
                evidence_id=f"E{len(included) + 1}",
                retrieval_rank=rank,
                source=source,
                text=result.content,
                token_count=0,
            )
            block = self._format_block(item)
            block_token_count = self.token_counter.count(block)
            item = ContextEvidence(
                evidence_id=item.evidence_id,
                retrieval_rank=item.retrieval_rank,
                source=item.source,
                text=item.text,
                token_count=block_token_count,
            )
            prospective_blocks = [*blocks, block]
            prospective_context = "\n\n".join(prospective_blocks)
            if self.token_counter.count(prospective_context) > self.token_budget:
                reason: ExcludedEvidenceReason = (
                    "passage_exceeds_budget"
                    if block_token_count > self.token_budget
                    else "token_budget"
                )
                excluded.append(
                    ExcludedEvidence(
                        rank,
                        source,
                        reason,
                        block_token_count,
                    )
                )
                continue

            included.append(item)
            blocks.append(block)

        context_text = "\n\n".join(blocks)
        return AssembledEvidenceContext(
            context_text=context_text,
            evidence=tuple(included),
            excluded=tuple(excluded),
            token_count=self.token_counter.count(context_text),
            token_budget=self.token_budget,
        )

    @staticmethod
    def _source(result: SemanticSearchResult) -> EvidenceSource:
        return EvidenceSource(
            chunk_id=result.chunk_id,
            document_id=result.document_id,
            filename=result.filename,
            chunk_index=result.chunk_index,
            page_start=result.page_start,
            page_end=result.page_end,
            char_start=result.char_start,
            char_end=result.char_end,
            section_path=result.section_path,
        )

    @staticmethod
    def _format_block(item: ContextEvidence) -> str:
        return json.dumps(
            {
                "evidence_id": item.evidence_id,
                "retrieval_rank": item.retrieval_rank,
                "source": {
                    "chunk_id": str(item.source.chunk_id),
                    "document_id": str(item.source.document_id),
                    "filename": item.source.filename,
                    "chunk_index": item.source.chunk_index,
                    "page_start": item.source.page_start,
                    "page_end": item.source.page_end,
                    "char_start": item.source.char_start,
                    "char_end": item.source.char_end,
                    "section_path": item.source.section_path,
                },
                "text": item.text,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
