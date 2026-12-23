"""Lightweight, lossless-leaning text cleaner for extracted document units."""

from __future__ import annotations

import re
import unicodedata

# Matches hyphenated line wraps common in PDF columns (e.g., "transfor-\nmation").
_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalize extracted text while preserving paragraph structure and citations.

    Operations:
    1. Unicode NFKC normalization (fixes ligatures like 'fi'/'fl' from PDFs).
    2. Standardize CRLF/CR line endings to LF.
    3. Strip non-printable control characters.
    4. Join hyphenated word wraps across line breaks.
    5. Collapse repeated spaces/tabs and excessive blank lines.
    """
    if not text:
        return ""

    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _CONTROL_CHARS_RE.sub("", normalized)
    normalized = _HYPHEN_WRAP_RE.sub(r"\1\2", normalized)

    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    joined = _MULTI_BLANK_LINES_RE.sub("\n\n", joined)
    return joined.strip()
