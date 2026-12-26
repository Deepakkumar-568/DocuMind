"""Deterministic citation extraction, validation, and evidence-status classification."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.ai_engine.prompts.rag_prompts import format_source_location
from app.ai_engine.retrieval.semantic_retriever import RetrievedPassage
from app.domain.entities.conversation import EvidenceStatus

# Matches inline source markers like [S1], [S2], [S1, S2], [S1; S3].
_BRACKET_GROUP_RE = re.compile(r"\[([^\[\]]+)\]")
_SOURCE_LABEL_RE = re.compile(r"\b(S\d+)\b")

_INSUFFICIENT_RE = re.compile(
    r"\b(?:"
    r"do(?:es)?\s+not\s+(?:contain|provide|include|mention|state)\s+"
    r"(?:any|enough|sufficient|specific|explicit)?\s*"
    r"(?:information|details|evidence|data)"
    r"|insufficient\s+(?:information|evidence|context)"
    r"|cannot\s+(?:answer|be\s+(?:answered|determined))\s+(?:this\s+question\s+)?(?:based\s+on|from)\s+the\s+provided"
    r"|not\s+(?:mentioned|stated|provided|specified|present)\s+in\s+the\s+provided"
    r"|no\s+(?:information|evidence|mention)\s+in\s+the\s+provided"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ValidatedCitation:
    """Verified citation guaranteed to point to an actually retrieved chunk."""

    source_label: str
    chunk_id: str
    document_id: str
    document_name: str
    location_text: str
    source_location: dict[str, Any]
    score: float
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_label": self.source_label,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "location_text": self.location_text,
            "source_location": self.source_location,
            "score": round(self.score, 6),
            "snippet": self.snippet,
        }


@dataclass(frozen=True)
class CitationValidationResult:
    """Outcome of validating inline citation labels against retrieved passages."""

    citations: list[ValidatedCitation]
    invalid_labels: list[str] = field(default_factory=list)
    evidence_status: EvidenceStatus = EvidenceStatus.INSUFFICIENT


def extract_cited_labels(answer_text: str) -> list[str]:
    """Return unique [S#] labels in order of first appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _BRACKET_GROUP_RE.finditer(answer_text):
        inner = match.group(1)
        for label in _SOURCE_LABEL_RE.findall(inner):
            if label not in seen:
                seen.add(label)
                ordered.append(label)
    return ordered


def strip_invalid_inline_citations(
    answer_text: str,
    invalid_labels: list[str] | set[str],
) -> str:
    """Remove rejected [S#] markers from answer prose while keeping valid citations intact.

    Handles standalone (`[S5]`), repeated (`[S5] [S5]`), and mixed groups
    (`[S1, S5]` -> `[S1]`, `[S5; S2; S9]` -> `[S2]`). Leaves non-citation
    brackets (such as `[0, 1]` or `[attention]`) untouched.
    """
    invalid_set = {lbl.strip() for lbl in invalid_labels if lbl and lbl.strip()}
    if not answer_text or not invalid_set:
        return answer_text

    def _replace_group(match: re.Match[str]) -> str:
        inner = match.group(1)
        labels = _SOURCE_LABEL_RE.findall(inner)
        if not labels:
            return match.group(0)
        # Only rewrite groups made solely of citation labels and delimiters.
        remainder = _SOURCE_LABEL_RE.sub("", inner)
        if re.sub(r"[\s,;and]+", "", remainder, flags=re.IGNORECASE):
            return match.group(0)
        kept = [lbl for lbl in labels if lbl not in invalid_set]
        if not kept:
            return ""
        # Preserve unique kept labels in order inside one clean bracket group.
        deduped_kept = list(dict.fromkeys(kept))
        return "[" + ", ".join(deduped_kept) + "]"

    cleaned = _BRACKET_GROUP_RE.sub(_replace_group, answer_text)
    # Collapse repeated horizontal spaces and remove stray space before punctuation
    # without flattening intentional newlines.
    lines = []
    for line in cleaned.splitlines():
        line = re.sub(r"[ \t]{2,}", " ", line)
        line = re.sub(r"[ \t]+([.,;:!?])", r"\1", line)
        lines.append(line.strip() if not line.strip() else line.rstrip())
    return "\n".join(lines).strip()


def strip_all_citations(answer_text: str) -> str:
    """Remove all [S#] citation tags (and leftover separator punctuation) from abstention text."""
    labels = extract_cited_labels(answer_text)
    if not labels:
        return answer_text
    cleaned = strip_invalid_inline_citations(answer_text, labels)
    # Remove leftover comma/semicolon separators between stripped tags (e.g., "question. , , .")
    cleaned = re.sub(r"(?:\s*[,;]\s*)+([.!?])", r"\1", cleaned)
    cleaned = re.sub(r"([.!?])\s*(?:[,;]\s*)+([.!?])", r"\1", cleaned)
    cleaned = re.sub(r"([.!?])\s*[.!?]+$", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    return cleaned.strip()


def looks_like_abstention(answer_text: str) -> bool:
    """Check whether the model explicitly indicated insufficient evidence."""
    return bool(_INSUFFICIENT_RE.search(answer_text))


def validate_citations(
    answer_text: str,
    source_map: dict[str, RetrievedPassage],
    *,
    snippet_chars: int = 240,
) -> CitationValidationResult:
    """Validate every citation label emitted by the LLM against `source_map`.

    Hallucinated/non-existent labels (e.g., [S99]) are recorded in `invalid_labels`
    and excluded from `citations`.
    """
    if not source_map or not answer_text.strip():
        return CitationValidationResult(
            citations=[],
            invalid_labels=[],
            evidence_status=EvidenceStatus.INSUFFICIENT,
        )

    labels = extract_cited_labels(answer_text)
    valid: list[ValidatedCitation] = []
    invalid: list[str] = []

    for label in labels:
        passage = source_map.get(label)
        if passage is None:
            invalid.append(label)
            continue
        loc = passage.source_location or {}
        doc_name = str(loc.get("document_name") or "Unknown document")
        raw_snippet = passage.text.strip()
        snippet = (
            raw_snippet[:snippet_chars].rstrip() + "..."
            if len(raw_snippet) > snippet_chars
            else raw_snippet
        )
        valid.append(
            ValidatedCitation(
                source_label=label,
                chunk_id=passage.chunk_id,
                document_id=passage.document_id,
                document_name=doc_name,
                location_text=format_source_location(loc),
                source_location=loc,
                score=passage.score,
                snippet=snippet,
            )
        )

    if looks_like_abstention(answer_text):
        evidence_status = EvidenceStatus.INSUFFICIENT
        # Do not attach misleading citations when the model explicitly abstained.
        return CitationValidationResult(
            citations=[],
            invalid_labels=invalid,
            evidence_status=evidence_status,
        )

    if valid and not invalid:
        evidence_status = EvidenceStatus.SUPPORTED
    elif valid and invalid:
        evidence_status = EvidenceStatus.PARTIAL
    else:
        # Answer made claims without any valid retrieved citation label.
        evidence_status = EvidenceStatus.PARTIAL

    return CitationValidationResult(
        citations=valid,
        invalid_labels=invalid,
        evidence_status=evidence_status,
    )
