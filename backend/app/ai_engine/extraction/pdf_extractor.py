"""PDF document extractor using PyMuPDF with optional Tesseract OCR fallback."""

from __future__ import annotations

import io
import shutil
import statistics
from typing import Any

import pymupdf

from app.ai_engine.extraction.base import (
    DocumentExtractor,
    ExtractionError,
    ExtractionResult,
)
from app.core.logging import get_logger
from app.domain.entities.document import ExtractedUnit, SourceType

logger = get_logger(__name__)

# Pages with fewer non-whitespace characters than this AND at least one image
# are treated as likely scanned pages.
_SCANNED_CHAR_THRESHOLD = 25
_OCR_DPI = 200


def _ocr_available() -> bool:
    """Check whether both pytesseract and the native `tesseract` binary exist."""
    if shutil.which("tesseract") is None:
        return False
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return True


def _run_page_ocr(page: pymupdf.Page) -> str:
    """Render a PDF page to an image and run Tesseract OCR."""
    import pytesseract
    from PIL import Image

    pix = page.get_pixmap(dpi=_OCR_DPI)
    image = Image.open(io.BytesIO(pix.tobytes("png")))
    return str(pytesseract.image_to_string(image)).strip()


def _extract_page_blocks(
    page: pymupdf.Page,
) -> list[tuple[str, bool]]:
    """Extract ordered (text, is_heading) blocks from a PDF page.

    Uses font size relative to the page's median font size and boldness flags
    as lightweight heading heuristics.
    """
    page_dict: dict[str, Any] = page.get_text("dict", sort=True)
    raw_lines: list[tuple[str, float, bool]] = []

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = "".join(span.get("text", "") for span in spans).strip()
            if not text:
                continue
            sizes = [float(span.get("size", 0.0)) for span in spans if span.get("text", "").strip()]
            flags = [int(span.get("flags", 0)) for span in spans if span.get("text", "").strip()]
            avg_size = statistics.fmean(sizes) if sizes else 0.0
            # Bit 4 (16) in PyMuPDF span flags denotes bold font.
            is_bold = bool(flags) and all(f & 16 for f in flags)
            raw_lines.append((text, avg_size, is_bold))

    if not raw_lines:
        return []

    font_sizes = [size for _, size, _ in raw_lines if size > 0]
    median_size = statistics.median(font_sizes) if font_sizes else 0.0

    grouped: list[tuple[str, bool]] = []
    current_lines: list[str] = []

    for text, size, is_bold in raw_lines:
        looks_like_heading = (
            len(text) <= 120
            and not text.endswith((".", ",", ";"))
            and (
                (median_size > 0 and size >= median_size + 1.5)
                or (is_bold and len(text.split()) <= 12)
            )
        )
        if looks_like_heading:
            if current_lines:
                grouped.append(("\n".join(current_lines), False))
                current_lines = []
            grouped.append((text, True))
        else:
            current_lines.append(text)

    if current_lines:
        grouped.append(("\n".join(current_lines), False))

    return grouped


class PDFExtractor(DocumentExtractor):
    """Extract text page by page from PDF files while preserving page numbers."""

    source_type = SourceType.PDF

    def __init__(self, *, enable_ocr: bool = True) -> None:
        self._enable_ocr = enable_ocr

    def extract(
        self,
        data: bytes,
        *,
        document_id: str,
        document_name: str,
    ) -> ExtractionResult:
        if not data:
            raise ExtractionError("PDF file is empty.")

        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise ExtractionError(f"Malformed or unreadable PDF file: {exc}") from exc

        units: list[ExtractedUnit] = []
        warnings: list[str] = []
        current_heading: str | None = None

        try:
            if doc.needs_pass:
                raise ExtractionError("Password-protected PDFs are not supported.")

            page_count = doc.page_count
            if page_count == 0:
                raise ExtractionError("PDF file contains no pages.")

            ocr_ready = self._enable_ocr and _ocr_available()

            for idx in range(page_count):
                page_number = idx + 1
                page = doc.load_page(idx)
                blocks = _extract_page_blocks(page)
                combined_text = "\n".join(text for text, _ in blocks)
                non_ws_len = len("".join(combined_text.split()))
                has_images = bool(page.get_images(full=False))

                # Detect likely scanned pages and optionally invoke Tesseract OCR.
                if non_ws_len < _SCANNED_CHAR_THRESHOLD and has_images:
                    if ocr_ready:
                        try:
                            ocr_text = _run_page_ocr(page)
                            if ocr_text:
                                units.append(
                                    ExtractedUnit(
                                        document_id=document_id,
                                        document_name=document_name,
                                        source_type=SourceType.PDF,
                                        text=ocr_text,
                                        extraction_method="tesseract_ocr",
                                        page_number=page_number,
                                        section_heading=current_heading,
                                    )
                                )
                                warnings.append(
                                    f"Page {page_number} appeared scanned and was processed with OCR."
                                )
                                continue
                        except Exception as exc:
                            msg = f"OCR failed on page {page_number}: {exc}"
                            logger.warning(msg)
                            warnings.append(msg)
                            continue
                    else:
                        warnings.append(
                            f"Page {page_number} appears scanned, but Tesseract OCR is not available."
                        )
                        continue

                if non_ws_len == 0:
                    warnings.append(f"Page {page_number} contains no extractable text.")
                    continue

                page_body_parts: list[str] = []
                for text, is_heading in blocks:
                    if is_heading:
                        if page_body_parts:
                            units.append(
                                ExtractedUnit(
                                    document_id=document_id,
                                    document_name=document_name,
                                    source_type=SourceType.PDF,
                                    text="\n".join(page_body_parts),
                                    extraction_method="pymupdf",
                                    page_number=page_number,
                                    section_heading=current_heading,
                                )
                            )
                            page_body_parts = []
                        current_heading = text
                    else:
                        page_body_parts.append(text)

                if page_body_parts:
                    units.append(
                        ExtractedUnit(
                            document_id=document_id,
                            document_name=document_name,
                            source_type=SourceType.PDF,
                            text="\n".join(page_body_parts),
                            extraction_method="pymupdf",
                            page_number=page_number,
                            section_heading=current_heading,
                        )
                    )
        finally:
            doc.close()

        if not units:
            detail = "; ".join(warnings) if warnings else "No extractable text found."
            raise ExtractionError(f"Could not extract any text from PDF: {detail}")

        return ExtractionResult(units=units, page_count=page_count, warnings=warnings)
