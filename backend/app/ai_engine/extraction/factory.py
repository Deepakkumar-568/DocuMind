"""Factory returning the appropriate extractor for each SourceType."""

from __future__ import annotations

from app.ai_engine.extraction.base import DocumentExtractor
from app.ai_engine.extraction.docx_extractor import DOCXExtractor
from app.ai_engine.extraction.pdf_extractor import PDFExtractor
from app.ai_engine.extraction.txt_extractor import TXTExtractor
from app.domain.entities.document import SourceType


def get_extractor(source_type: SourceType, *, enable_ocr: bool = True) -> DocumentExtractor:
    """Instantiate the extractor matching `source_type`."""
    if source_type == SourceType.PDF:
        return PDFExtractor(enable_ocr=enable_ocr)
    if source_type == SourceType.DOCX:
        return DOCXExtractor()
    if source_type == SourceType.TXT:
        return TXTExtractor()
    raise ValueError(f"Unsupported source type: {source_type}")
