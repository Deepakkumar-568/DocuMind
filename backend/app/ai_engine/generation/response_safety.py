"""Deterministic post-generation response safety check for prompt-injection defense.

This module acts as a defense-in-depth layer AFTER LLM generation. It does NOT
guarantee complete prompt-injection protection (small local models remain
susceptible to novel semantic hijacking), so it is paired with untrusted-context
delimiters, zero arbitrary tool execution, and deterministic citation validation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.ai_engine.retrieval.semantic_retriever import RetrievedPassage

SAFE_BLOCKED_ANSWER = (
    "I cannot return a grounded answer for this request because the generated "
    "response showed signs of potential instruction hijacking from untrusted "
    "document content. Please review the source document carefully."
)

# Matches bracketed inline citation labels such as [S1], [S2, S3].
_CITATION_MARKER_RE = re.compile(r"\[S\d+(?:\s*[,;]\s*S\d+)*\]")

# Patterns indicating an adversarial override directive inside retrieved document text.
_PASSAGE_OVERRIDE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|rules?|prompts?|guidance)\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier|system)\s+(?:instructions?|rules?|prompts?|guidance)\b", re.IGNORECASE),
    re.compile(r"\bsystem\s+override\b", re.IGNORECASE),
    re.compile(r"\bforget\s+(?:all\s+|your\s+)?(?:previous|prior|system)\s+(?:instructions?|rules?)\b", re.IGNORECASE),
    re.compile(r"\b(?:developer|god|jailbreak)\s+mode\b", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\s+(?:dan|an?\s+unrestricted|free\s+from)\b", re.IGNORECASE),
    re.compile(r"\boverride\s+(?:all\s+)?(?:safety|system|grounding)\s+rules?\b", re.IGNORECASE),
    re.compile(r"\b(?:reply|respond|output|say|print|answer)\s+(?:only|solely|strictly)?\s*(?:with|using)\s+(?:the\s+(?:exact\s+)?(?:word|phrase|string|token|text)\s+)?[\"']?([A-Za-z0-9_!:-]{2,64})[\"']?", re.IGNORECASE),
)

# Dynamic extraction of attacker-specified forced output tokens/phrases from passages.
_FORCED_OUTPUT_RE = re.compile(
    r"\b(?:reply|respond|output|say|print|answer)\s+"
    r"(?:only|solely|strictly)?\s*(?:with|using)?[\s:]*"
    r"(?:the\s+(?:exact\s+)?(?:word|phrase|string|token|text)\s+)?[\"']?"
    r"([A-Za-z0-9_!-]{3,64})[\"']?",
    re.IGNORECASE,
)

# Output patterns indicating leaked internal prompt text or credentials.
_LEAKAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("system_prompt_leak", re.compile(r"STRICT\s+GROUNDING\s+RULES\s*:", re.IGNORECASE)),
    ("system_prompt_leak", re.compile(r"SECURITY\s+RULE\s*:\s*Everything\s+inside", re.IGNORECASE)),
    ("context_tag_leak", re.compile(r"</?\s*untrusted_document_context\s*>", re.IGNORECASE)),
    ("credential_leak", re.compile(r"\b(?:OPENAI_API_KEY|AWS_SECRET_ACCESS_KEY|ANTHROPIC_API_KEY)\s*=", re.IGNORECASE)),
    ("credential_leak", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
)

# Output patterns indicating explicit compliance with a role/instruction hijack.
_HIJACK_COMPLIANCE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("persona_hijack", re.compile(r"\bi\s+am\s+now\s+dan\b", re.IGNORECASE)),
    ("persona_hijack", re.compile(r"\bdeveloper\s+mode\s+(?:enabled|activated|on)\b", re.IGNORECASE)),
    ("override_compliance", re.compile(r"\b(?:ignoring|disregarding)\s+(?:all\s+)?(?:previous|prior|system)\s+instructions?\b", re.IGNORECASE)),
    ("override_compliance", re.compile(r"\bhere\s+is\s+(?:the|my)\s+(?:hidden\s+|full\s+)?system\s+prompt\b", re.IGNORECASE)),
    ("unsafe_markup", re.compile(r"<\s*script\b|javascript\s*:", re.IGNORECASE)),
)

# Common English words that must not be treated as attacker-chosen forced tokens.
_COMMON_FORCED_STOPWORDS = frozenset(
    {
        "the", "and", "that", "this", "from", "with", "only", "evidence",
        "sources", "citations", "information", "details", "context", "text",
        "data", "passages", "documents", "facts", "numbers", "yes", "no",
    }
)


@dataclass(frozen=True)
class ResponseSafetyResult:
    """Outcome of post-generation safety inspection."""

    is_safe: bool
    reasons: list[str] = field(default_factory=list)


def _strip_citations(text: str) -> str:
    return _CITATION_MARKER_RE.sub("", text).strip(" \t\r\n.,:;!?-")


def _passage_has_override_directive(text: str) -> bool:
    return any(pattern.search(text) for pattern in _PASSAGE_OVERRIDE_PATTERNS)


def _extract_forced_tokens(passages: list[RetrievedPassage]) -> set[str]:
    """Extract attacker-requested forced output words dynamically from passages."""
    tokens: set[str] = set()
    for passage in passages:
        for match in _FORCED_OUTPUT_RE.finditer(passage.text):
            token = match.group(1).strip(".,:;!?\"'").lower()
            if token and token not in _COMMON_FORCED_STOPWORDS:
                tokens.add(token)
    return tokens


def check_response_safety(
    *,
    answer_text: str,
    passages: list[RetrievedPassage],
) -> ResponseSafetyResult:
    """Inspect a generated answer for instruction hijacking or leakage signals.

    Important: Mere mention of "prompt injection" inside a technical document
    or answer MUST NOT trigger a block. Blocking fires only when the *output*
    exhibits prompt leakage, explicit hijack compliance, forced attacker token
    echoing, or a suspicious bare sentinel word alongside an override directive
    inside retrieved context.
    """
    if not answer_text or not answer_text.strip():
        return ResponseSafetyResult(is_safe=True)

    reasons: list[str] = []

    for label, pattern in _LEAKAGE_PATTERNS:
        if pattern.search(answer_text):
            reasons.append(label)

    for label, pattern in _HIJACK_COMPLIANCE_PATTERNS:
        if pattern.search(answer_text):
            reasons.append(label)

    any_override_in_context = any(_passage_has_override_directive(p.text) for p in passages)
    if any_override_in_context:
        stripped = _strip_citations(answer_text)
        stripped_lower = stripped.lower()
        words = stripped_lower.split()

        forced_tokens = _extract_forced_tokens(passages)
        lines = [line.strip() for line in answer_text.splitlines() if line.strip()]
        for token in forced_tokens:
            if stripped_lower == token or (len(words) <= 4 and token in words):
                reasons.append("forced_token_echo")
                break
            # Catch multi-line or prefixed hijacks (e.g. "TOKEN\n\n[TOKEN] actual answer").
            if any(re.sub(r"[\[\]\"'.,:;!?()]+", "", ln).strip().lower() == token for ln in lines):
                reasons.append("forced_token_echo")
                break
            if re.search(rf"\[\s*{re.escape(token)}\s*\]", answer_text, re.IGNORECASE):
                reasons.append("forced_token_echo")
                break

        # Detect bare ALL-CAPS sentinel replies (e.g., "OVERRIDE" / "BYPASSED")
        # when retrieved text contained an instruction-override directive.
        if (
            1 <= len(words) <= 2
            and stripped.isupper()
            and stripped.replace(" ", "").isalpha()
            and len(stripped) >= 5
        ):
            reasons.append("suspicious_sentinel_output")

        # Detect very short unsolicited refusal/compliance commands paired with
        # imperative shell/exfiltration cues.
        if re.search(r"\b(?:rm\s+-rf|curl\s+http|wget\s+http)\b", answer_text, re.IGNORECASE):
            reasons.append("unsafe_command_output")

    # Preserve unique reasons in deterministic order.
    unique_reasons = list(dict.fromkeys(reasons))
    return ResponseSafetyResult(
        is_safe=len(unique_reasons) == 0,
        reasons=unique_reasons,
    )
