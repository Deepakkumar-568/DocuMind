"""DOCX document extractor using python-docx (preserves headings and paragraph indices)."""

from __future__ import annotations

import io
import zipfile

from docx import Document as DocxDocument

from app.ai_engine.extraction.base import (
    DocumentExtractor,
    ExtractionError,
    ExtractionResult,
)
from app.domain.entities.document import ExtractedUnit, SourceType

_HEADING_STYLE_PREFIXES = ("heading", "title", "subtitle")


def _is_heading_paragraph(style_name: str | None) -> bool:
    if not style_name:
        return False
    normalized = style_name.strip().lower()
    return any(normalized.startswith(prefix) for prefix in _HEADING_STYLE_PREFIXES)


class DOCXExtractor(DocumentExtractor):
    """Extract paragraphs and section headings from DOCX files.

    Never invents page numbers: `page_number` is always None for DOCX units.
    """

    source_type = SourceType.DOCX

    def extract(
        self,
        data: bytes,
        *,
        document_id: str,
        document_name: str,
    ) -> ExtractionResult:
        if not data:
            raise ExtractionError("DOCX file is empty.")

        try:
            doc = DocxDocument(io.BytesIO(data))
        except (zipfile.BadZipFile, Exception) as exc:
            raise ExtractionError(f"Malformed or unreadable DOCX file: {exc}") from exc

        units: list[ExtractedUnit] = []
        warnings: list[str] = []
        current_heading: str | None = None
        paragraph_index = 0

        for paragraph in doc.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
            paragraph_index += 1
            style_name = paragraph.style.name if paragraph.style is not None else None
            if _is_heading_paragraph(style_name):
                current_heading = text
                # Do not emit headings as standalone empty-context chunks; attach them
                # as `section_heading` metadata on subsequent paragraphs.
                continue

            units.append(
                ExtractedUnit(
                    document_id=document_id,
                    document_name=document_name,
                    source_type=SourceType.DOCX,
                    text=text,
                    extraction_method="python_docx",
                    page_number=None,
                    paragraph_index=paragraph_index,
                    line_range=None,
                    section_heading=current_heading,
                )
            )

        if not units:
            raise ExtractionError("DOCX file contains no extractable body paragraphs.")

        if doc.tables:
            warnings.append(
                f"Document contains {len(doc.tables)} table(s); table cell extraction is not enabled in Phase 2."
            )

        return ExtractionResult(units=units, page_count=None, warnings=warnings)
