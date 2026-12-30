from dataclasses import dataclass
from typing import Protocol

import fitz

from app.core.exceptions import ParsingError, PermanentParsingError


@dataclass(frozen=True)
class ParsedBlock:
    text: str
    page_number: int
    char_start: int
    char_end: int
    bbox: dict[str, float] | None


@dataclass(frozen=True)
class ParsedPage:
    page_number: int
    text: str
    char_start: int
    char_end: int
    blocks: list[ParsedBlock]


@dataclass(frozen=True)
class ParsedDocument:
    title: str | None
    author: str | None
    page_count: int
    pages: list[ParsedPage]
    requires_ocr: bool


class PdfParser(Protocol):
    def parse(self, data: bytes) -> ParsedDocument:
        ...


class PyMuPdfParser:
    def parse(self, data: bytes) -> ParsedDocument:
        try:
            pdf = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise PermanentParsingError("PDF could not be opened") from exc

        try:
            if pdf.is_encrypted:
                raise PermanentParsingError("Encrypted PDFs are not supported")

            pages: list[ParsedPage] = []
            total_chars = 0
            extractable_chars = 0

            for page_index in range(pdf.page_count):
                page = pdf.load_page(page_index)
                text = page.get_text("text")
                page_start = total_chars
                char_start = page_start
                char_end = page_start + len(text)
                blocks: list[ParsedBlock] = []

                for raw_block in page.get_text("dict").get("blocks", []):
                    if raw_block.get("type") != 0:
                        continue
                    block_text = "".join(
                        span["text"]
                        for line in raw_block.get("lines", [])
                        for span in line.get("spans", [])
                    )
                    if not block_text.strip():
                        continue
                    rect = raw_block.get("bbox")
                    bbox = (
                        {
                            "x0": float(rect[0]),
                            "y0": float(rect[1]),
                            "x1": float(rect[2]),
                            "y1": float(rect[3]),
                        }
                        if rect
                        else None
                    )
                    block_start = text.find(block_text)
                    if block_start < 0:
                        block_start = len(text)
                    blocks.append(
                        ParsedBlock(
                            text=block_text,
                            page_number=page_index + 1,
                            char_start=char_start + block_start,
                            char_end=char_start + block_start + len(block_text),
                            bbox=bbox,
                        )
                    )

                pages.append(
                    ParsedPage(
                        page_number=page_index + 1,
                        text=text,
                        char_start=char_start,
                        char_end=char_end,
                        blocks=blocks,
                    )
                )
                extractable_chars += len(text.strip())
                total_chars = char_end
                if page_index + 1 < pdf.page_count:
                    total_chars += 1

            metadata = pdf.metadata or {}
            return ParsedDocument(
                title=metadata.get("title") or None,
                author=metadata.get("author") or None,
                page_count=pdf.page_count,
                pages=pages,
                requires_ocr=pdf.page_count > 0 and extractable_chars == 0,
            )
        except PermanentParsingError:
            raise
        except Exception as exc:
            raise ParsingError("PDF parsing failed") from exc
        finally:
            pdf.close()
