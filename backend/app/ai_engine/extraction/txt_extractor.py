"""Plain-text document extractor preserving paragraph indices and line ranges."""

from __future__ import annotations

import re

from app.ai_engine.extraction.base import (
    DocumentExtractor,
    ExtractionError,
    ExtractionResult,
)
from app.domain.entities.document import ExtractedUnit, SourceType

_MARKDOWN_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$")
_NUMBERED_HEADING_RE = re.compile(r"^\d+(\.\d+)*\s+[A-Z][^\n.]{2,90}$")


def _detect_heading(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 100:
        return None
    md_match = _MARKDOWN_HEADING_RE.match(stripped)
    if md_match:
        return md_match.group(1).strip()
    if _NUMBERED_HEADING_RE.match(stripped):
        return stripped
    # Treat short ALL-CAPS lines with at least 3 letters as section headers.
    letters = [ch for ch in stripped if ch.isalpha()]
    if len(letters) >= 3 and stripped.isupper() and not stripped.endswith("."):
        return stripped
    return None


def _decode_text(data: bytes) -> tuple[str, list[str]]:
    if b"\x00" in data:
        raise ExtractionError("TXT file appears to contain binary data.")
    warnings: list[str] = []
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return data.decode(encoding), warnings
        except UnicodeDecodeError:
            continue
    warnings.append("File was not valid UTF-8; decoded using latin-1 fallback.")
    return data.decode("latin-1"), warnings


class TXTExtractor(DocumentExtractor):
    """Extract paragraphs, headings, and exact 1-indexed line ranges from TXT files.

    Never invents page numbers: `page_number` is always None for TXT units.
    """

    source_type = SourceType.TXT

    def extract(
        self,
        data: bytes,
        *,
        document_id: str,
        document_name: str,
    ) -> ExtractionResult:
        if not data:
            raise ExtractionError("TXT file is empty.")

        decoded, warnings = _decode_text(data)
        lines = decoded.splitlines()
        units: list[ExtractedUnit] = []
        current_heading: str | None = None
        paragraph_index = 0

        buffer: list[str] = []
        start_line: int | None = None
        end_line: int | None = None

        def _flush_buffer() -> None:
            nonlocal paragraph_index, buffer, start_line, end_line
            if not buffer or start_line is None or end_line is None:
                buffer = []
                start_line = None
                end_line = None
                return
            text = "\n".join(buffer).strip()
            if text:
                paragraph_index += 1
                units.append(
                    ExtractedUnit(
                        document_id=document_id,
                        document_name=document_name,
                        source_type=SourceType.TXT,
                        text=text,
                        extraction_method="plain_text",
                        page_number=None,
                        paragraph_index=paragraph_index,
                        line_range=(start_line, end_line),
                        section_heading=current_heading,
                    )
                )
            buffer = []
            start_line = None
            end_line = None

        for line_num, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped:
                _flush_buffer()
                continue

            heading = _detect_heading(stripped)
            if heading is not None:
                _flush_buffer()
                current_heading = heading
                continue

            if start_line is None:
                start_line = line_num
            end_line = line_num
            buffer.append(stripped)

        _flush_buffer()

        if not units:
            raise ExtractionError("TXT file contains no extractable text.")

        return ExtractionResult(units=units, page_count=None, warnings=warnings)
