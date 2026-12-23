"""Unit tests for PDF, DOCX, and TXT extraction and text preprocessing."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest
from docx import Document as DocxDocument

from app.ai_engine.extraction.base import ExtractionError
from app.ai_engine.extraction.docx_extractor import DOCXExtractor
from app.ai_engine.extraction.pdf_extractor import PDFExtractor
from app.ai_engine.extraction.txt_extractor import TXTExtractor
from app.ai_engine.preprocessing.text_cleaner import clean_text
from app.domain.entities.document import SourceType

SAMPLE_DIR = Path(__file__).resolve().parents[3] / "data" / "sample_documents"


def _make_image_only_pdf() -> bytes:
    """Build a 1-page PDF containing only an embedded image (simulated scan)."""
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=200)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100), False)
    pix.clear_with(255)
    page.insert_image(pymupdf.Rect(10, 10, 190, 190), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return data


def test_pdf_extractor_preserves_pages_and_headings() -> None:
    pdf_bytes = (SAMPLE_DIR / "transformer_architecture_notes.pdf").read_bytes()
    result = PDFExtractor().extract(
        pdf_bytes,
        document_id="doc-pdf",
        document_name="transformer_architecture_notes.pdf",
    )
    assert result.page_count == 4
    assert {u.page_number for u in result.units} == {1, 2, 3, 4}
    assert all(u.source_type == SourceType.PDF for u in result.units)
    assert all(u.extraction_method == "pymupdf" for u in result.units)
    assert any(
        u.section_heading and "Scaled Dot-Product Attention" in u.section_heading
        for u in result.units
    )


def test_pdf_extractor_handles_scanned_page_without_ocr() -> None:
    scanned_pdf = _make_image_only_pdf()
    with patch("app.ai_engine.extraction.pdf_extractor._ocr_available", return_value=False):
        with pytest.raises(ExtractionError, match="scanned"):
            PDFExtractor(enable_ocr=True).extract(
                scanned_pdf,
                document_id="doc-scan",
                document_name="scan.pdf",
            )


def test_pdf_extractor_uses_ocr_fallback_when_available() -> None:
    scanned_pdf = _make_image_only_pdf()
    with (
        patch("app.ai_engine.extraction.pdf_extractor._ocr_available", return_value=True),
        patch(
            "app.ai_engine.extraction.pdf_extractor._run_page_ocr",
            return_value="Recovered OCR text from scanned page.",
        ),
    ):
        result = PDFExtractor(enable_ocr=True).extract(
            scanned_pdf,
            document_id="doc-scan",
            document_name="scan.pdf",
        )
    assert len(result.units) == 1
    assert result.units[0].extraction_method == "tesseract_ocr"
    assert result.units[0].page_number == 1
    assert "OCR" in result.warnings[0]


def test_pdf_extractor_rejects_corrupt_and_empty() -> None:
    extractor = PDFExtractor()
    with pytest.raises(ExtractionError, match="empty"):
        extractor.extract(b"", document_id="d1", document_name="empty.pdf")
    with pytest.raises(ExtractionError, match="Malformed"):
        extractor.extract(b"%PDF-1.4 garbage bytes", document_id="d2", document_name="bad.pdf")


def test_docx_extractor_preserves_headings_and_never_invents_page_numbers() -> None:
    docx_bytes = (SAMPLE_DIR / "rag_systems_overview.docx").read_bytes()
    result = DOCXExtractor().extract(
        docx_bytes,
        document_id="doc-docx",
        document_name="rag_systems_overview.docx",
    )
    assert result.page_count is None
    assert all(u.page_number is None for u in result.units)
    assert all(u.paragraph_index is not None for u in result.units)
    assert all(u.line_range is None for u in result.units)
    assert any(
        u.section_heading and "Cross-Encoder Reranking" in u.section_heading
        for u in result.units
    )


def test_docx_extractor_rejects_corrupt_and_heading_only() -> None:
    extractor = DOCXExtractor()
    with pytest.raises(ExtractionError, match="Malformed"):
        extractor.extract(b"not a zip", document_id="d1", document_name="bad.docx")

    buf = io.BytesIO()
    doc = DocxDocument()
    doc.add_heading("Only a Heading", level=1)
    doc.save(buf)
    with pytest.raises(ExtractionError, match="no extractable body paragraphs"):
        extractor.extract(buf.getvalue(), document_id="d2", document_name="empty.docx")


def test_txt_extractor_preserves_line_ranges_and_never_invents_page_numbers() -> None:
    txt_bytes = (SAMPLE_DIR / "evaluation_methodology.txt").read_bytes()
    result = TXTExtractor().extract(
        txt_bytes,
        document_id="doc-txt",
        document_name="evaluation_methodology.txt",
    )
    assert result.page_count is None
    assert all(u.page_number is None for u in result.units)
    assert all(u.paragraph_index is not None for u in result.units)
    assert all(u.line_range is not None and u.line_range[0] <= u.line_range[1] for u in result.units)
    assert any(u.section_heading == "2. Core Retrieval Metrics" for u in result.units)


def test_txt_extractor_rejects_binary_and_whitespace_only() -> None:
    extractor = TXTExtractor()
    with pytest.raises(ExtractionError, match="binary"):
        extractor.extract(b"hello\x00world", document_id="d1", document_name="bin.txt")
    with pytest.raises(ExtractionError, match="no extractable text"):
        extractor.extract(b"   \n\n\t  ", document_id="d2", document_name="blank.txt")


def test_clean_text_fixes_hyphen_wraps_and_preserves_paragraphs() -> None:
    raw = "Transfor-\nmation   is\timportant.\r\n\r\n\r\nNext\x07 paragraph with  fi ligature."
    cleaned = clean_text(raw)
    assert cleaned == "Transformation is important.\n\nNext paragraph with fi ligature."
