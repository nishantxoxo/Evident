from dataclasses import dataclass
from typing import Protocol

import tiktoken

from app.core.config import Settings
from app.services.ingestion.parser import ParsedDocument, ParsedPage


@dataclass(frozen=True)
class DocumentChunkData:
    chunk_index: int
    content: str
    token_count: int
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    section_path: str | None
    bounding_boxes: list[dict] | None
    chunking_strategy: str
    chunking_version: str


class ChunkingStrategy(Protocol):
    def chunk(self, pages: list[ParsedPage]) -> list[DocumentChunkData]:
        ...


class TokenCounter:
    def __init__(self) -> None:
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def encode(self, text: str) -> list[int]:
        return self.encoding.encode(text, disallowed_special=())

    def decode(self, token_ids: list[int]) -> str:
        return self.encoding.decode(token_ids)

    def count(self, text: str) -> int:
        return len(self.encode(text))


class FixedSizeChunker:
    def __init__(
        self,
        chunk_size: int,
        overlap: int,
        version: str = "1",
    ) -> None:
        if overlap >= chunk_size:
            raise ValueError("Chunk overlap must be smaller than chunk size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.version = version
        self.tokenizer = TokenCounter()

    def chunk(self, pages: list[ParsedPage]) -> list[DocumentChunkData]:
        if not pages:
            return []

        text_parts: list[str] = []
        page_starts: list[tuple[int, int, int]] = []
        cursor = 0
        for page in pages:
            if text_parts:
                text_parts.append("\n\n")
                cursor += 2
            start = cursor
            text_parts.append(page.text)
            cursor += len(page.text)
            page_starts.append((page.page_number, start, cursor))

        text = "".join(text_parts)
        token_ids = self.tokenizer.encode(text)
        if not token_ids:
            return []

        chunks: list[DocumentChunkData] = []
        cursor_token = 0
        search_cursor = 0
        while cursor_token < len(token_ids):
            end_token = min(cursor_token + self.chunk_size, len(token_ids))
            chunk_text = self.tokenizer.decode(token_ids[cursor_token:end_token])
            char_start = text.find(chunk_text, search_cursor)
            if char_start < 0:
                char_start = min(search_cursor, len(text))
            char_end = min(char_start + len(chunk_text), len(text))

            page_start = self._page_for_offset(page_starts, char_start)
            page_end = self._page_for_offset(page_starts, max(char_start, char_end - 1))
            chunks.append(
                DocumentChunkData(
                    chunk_index=len(chunks),
                    content=chunk_text.strip(),
                    token_count=len(token_ids[cursor_token:end_token]),
                    page_start=page_start,
                    page_end=page_end,
                    char_start=char_start,
                    char_end=char_end,
                    section_path=None,
                    bounding_boxes=None,
                    chunking_strategy="fixed",
                    chunking_version=self.version,
                )
            )
            search_cursor = char_end
            if end_token == len(token_ids):
                break
            cursor_token = max(cursor_token + 1, end_token - self.overlap)

        return [chunk for chunk in chunks if chunk.content]

    @staticmethod
    def _page_for_offset(
        page_starts: list[tuple[int, int, int]],
        offset: int,
    ) -> int:
        for page_number, start, end in reversed(page_starts):
            if offset >= start:
                return page_number
        return page_starts[0][0]


class StructureAwareChunker:
    def __init__(self, max_tokens: int, version: str = "1") -> None:
        self.max_tokens = max_tokens
        self.version = version
        self.tokenizer = TokenCounter()

    def chunk(self, pages: list[ParsedPage]) -> list[DocumentChunkData]:
        units: list[tuple[str, int, int, str | None, list[dict]]] = []

        for page in pages:
            heading = None
            if page.blocks:
                for block in page.blocks:
                    text = block.text.strip()
                    if text:
                        if self._looks_like_heading(text):
                            heading = text[:200]
                        units.append(
                            (
                                text,
                                block.char_start,
                                block.char_end,
                                heading,
                                [block.bbox] if block.bbox else [],
                            )
                        )
            else:
                for paragraph in page.text.split("\n\n"):
                    text = paragraph.strip()
                    if text:
                        start = page.char_start + page.text.find(text)
                        units.append((text, start, start + len(text), heading, []))

        chunks: list[DocumentChunkData] = []
        current: list[str] = []
        current_tokens = 0
        current_start = 0
        current_end = 0
        current_heading: str | None = None
        current_boxes: list[dict] = []
        current_pages: list[int] = []

        def flush() -> None:
            nonlocal current, current_tokens, current_start, current_end
            nonlocal current_heading, current_boxes, current_pages
            if not current:
                return
            content = "\n\n".join(current).strip()
            if content:
                page_start = min(current_pages)
                page_end = max(current_pages)
                chunks.append(
                    DocumentChunkData(
                        chunk_index=len(chunks),
                        content=content,
                        token_count=self.tokenizer.count(content),
                        page_start=page_start,
                        page_end=page_end,
                        char_start=current_start,
                        char_end=current_end,
                        section_path=current_heading,
                        bounding_boxes=current_boxes or None,
                        chunking_strategy="structure",
                        chunking_version=self.version,
                    )
                )
            current = []
            current_tokens = 0
            current_boxes = []
            current_pages = []

        for text, char_start, char_end, heading, boxes in units:
            tokens = self.tokenizer.count(text)
            page = next(
                (page.page_number for page in pages if page.char_start <= char_start <= page.char_end),
                1,
            )
            if current and (
                current_tokens + tokens > self.max_tokens
                or (heading and heading != current_heading)
            ):
                flush()

            if not current:
                current_start = char_start
                current_heading = heading
            current.append(text)
            current_end = char_end
            current_tokens += tokens
            current_boxes.extend(boxes)
            current_pages.append(page)

            if tokens > self.max_tokens:
                flush()

        flush()
        return chunks

    @staticmethod
    def _looks_like_heading(text: str) -> bool:
        stripped = text.strip()
        if not stripped or len(stripped) > 160:
            return False
        words = stripped.split()
        return (
            len(words) <= 12
            and (stripped.isupper() or stripped.endswith(":"))
        )


def create_chunking_strategy(settings: Settings) -> ChunkingStrategy:
    if settings.chunking_strategy == "structure":
        return StructureAwareChunker(
            max_tokens=max(settings.fixed_chunk_size_tokens, 512),
            version=settings.chunking_version,
        )
    return FixedSizeChunker(
        chunk_size=settings.fixed_chunk_size_tokens,
        overlap=settings.fixed_chunk_overlap_tokens,
        version=settings.chunking_version,
    )
