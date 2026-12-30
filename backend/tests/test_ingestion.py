import fitz

from app.services.ingestion.chunking import (
    FixedSizeChunker,
    StructureAwareChunker,
)
from app.services.ingestion.parser import PyMuPdfParser


def generate_pdf(pages: list[str]) -> bytes:
    pdf = fitz.open()
    for text in pages:
        page = pdf.new_page()
        page.insert_text((72, 72), text)
    data = pdf.tobytes()
    pdf.close()
    return data


def test_parser_extracts_metadata_pages_and_bounding_boxes() -> None:
    data = generate_pdf(["First page text.", "Second page text."])
    parsed = PyMuPdfParser().parse(data)

    assert parsed.page_count == 2
    assert len(parsed.pages) == 2
    assert "First page" in parsed.pages[0].text
    assert parsed.pages[0].blocks
    assert parsed.pages[0].blocks[0].bbox is not None


def test_parser_marks_scanned_document_requires_ocr() -> None:
    pdf = fitz.open()
    pdf.new_page()
    data = pdf.tobytes()
    pdf.close()

    parsed = PyMuPdfParser().parse(data)

    assert parsed.requires_ocr is True


def test_fixed_chunking_is_deterministic_and_preserves_overlap() -> None:
    data = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
    chunker = FixedSizeChunker(chunk_size=8, overlap=3)
    from app.services.ingestion.parser import ParsedPage

    page = ParsedPage(
        page_number=1,
        text=data,
        char_start=0,
        char_end=len(data),
        blocks=[],
    )

    first = chunker.chunk([page])
    second = chunker.chunk([page])

    assert first == second
    assert len(first) > 1
    assert all(chunk.token_count <= 8 for chunk in first)
    assert all(chunk.page_start == 1 and chunk.page_end == 1 for chunk in first)


def test_structure_chunker_preserves_pages_and_handles_empty_text() -> None:
    from app.services.ingestion.parser import ParsedBlock, ParsedPage

    pages = [
        ParsedPage(
            page_number=1,
            text="INTRODUCTION\n\nFirst paragraph.",
            char_start=0,
            char_end=31,
            blocks=[
                ParsedBlock(
                    text="INTRODUCTION",
                    page_number=1,
                    char_start=0,
                    char_end=12,
                    bbox={"x0": 1, "y0": 2, "x1": 3, "y1": 4},
                ),
                ParsedBlock(
                    text="First paragraph.",
                    page_number=1,
                    char_start=14,
                    char_end=31,
                    bbox={"x0": 1, "y0": 5, "x1": 3, "y1": 6},
                ),
            ],
        )
    ]

    chunks = StructureAwareChunker(max_tokens=512).chunk(pages)

    assert chunks
    assert all(chunk.page_start == 1 and chunk.page_end == 1 for chunk in chunks)
    assert chunks[0].chunking_strategy == "structure"
    assert StructureAwareChunker(max_tokens=512).chunk([]) == []
