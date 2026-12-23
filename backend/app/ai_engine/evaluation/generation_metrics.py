"""Phase 7 generation, grounding, and context-precision evaluation metrics.

All metrics distinguish:
- Deterministic algorithmic checks (Context Precision@K, Token F1 vs human
  reference, Embedding cosine relevancy, Lexical citation-support proxy).
- Automated LLM-as-judge estimates (explicitly flagged as non-calibrated and
  susceptible to same-family self-preference bias when judged by the same model).

Never fabricates missing scores: absent references or malformed judge outputs
return `None` with explicit status flags.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from app.ai_engine.evaluation.retrieval_metrics import passage_matches_any_snippet
from app.ai_engine.generation.citation_validator import extract_cited_labels
from app.ai_engine.retrieval.semantic_retriever import RetrievedPassage
from app.domain.interfaces.llm import LLMMessage, LLMProvider

_WORD_RE = re.compile(r"[a-z0-9]+(?:[._@-][a-z0-9]+)*")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CITATION_STRIP_RE = re.compile(r"\[S\d+(?:\s*[,;]\s*S\d+)*\]")
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
        "was", "were", "will", "with", "this", "these", "those", "which", "who",
        "what", "when", "where", "why", "how", "can", "into", "their", "they",
        "there", "than", "then", "also", "such", "only", "both", "each", "more",
        "most", "very", "used", "using", "between", "about", "document",
        "documents", "passage", "passages", "provided", "source", "sources",
    }
)


def _content_tokens(text: str) -> list[str]:
    cleaned = _CITATION_STRIP_RE.sub(" ", text).lower()
    return [tok for tok in _WORD_RE.findall(cleaned) if tok not in _STOPWORDS]


def validate_eval_record(item: Any) -> tuple[bool, list[str]]:
    """Validate an evaluation dataset record without throwing on malformed input."""
    if not isinstance(item, dict):
        return False, ["record_not_dict"]
    errors: list[str] = []
    for req in ("question_id", "question", "category", "answerability_status"):
        val = item.get(req)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"missing_or_blank_{req}")

    status = item.get("answerability_status")
    if status not in ("answerable", "unanswerable"):
        errors.append("invalid_answerability_status")
    elif status == "unanswerable":
        if item.get("expected_sources"):
            errors.append("unanswerable_has_expected_sources")
        if item.get("relevant_passages"):
            errors.append("unanswerable_has_relevant_passages")
    elif status == "answerable":
        if not isinstance(item.get("expected_sources"), list) or not item.get("expected_sources"):
            errors.append("answerable_missing_expected_sources")
        if not isinstance(item.get("relevant_passages"), list) or not item.get("relevant_passages"):
            errors.append("answerable_missing_relevant_passages")
    return len(errors) == 0, errors


def context_precision_at_k(
    passages: list[RetrievedPassage],
    relevant_snippets: list[str],
    k: int = 5,
) -> float:
    """Rank-sensitive Context Precision@K (Average Precision up to rank K).

    Formula:
        CP@K = (sum_{i=1..K} Precision@i * rel(i)) / (sum_{i=1..K} rel(i))

    Returns 0.0 when no retrieved passage in top-K matches any ground-truth snippet.
    """
    if k <= 0 or not passages or not relevant_snippets:
        return 0.0
    top = passages[:k]
    hits = 0
    precision_sum = 0.0
    for rank, passage in enumerate(top, start=1):
        if passage_matches_any_snippet(passage.text, relevant_snippets):
            hits += 1
            precision_sum += hits / rank
    if hits == 0:
        return 0.0
    return precision_sum / hits


def token_f1_score(prediction: str, reference: str | None) -> float | None:
    """Compute unigram token-overlap F1 against a human-reviewed reference answer.

    Returns `None` when `reference` is missing/blank instead of fabricating 0.0.
    """
    if reference is None or not str(reference).strip():
        return None
    pred_tokens = _content_tokens(prediction)
    ref_tokens = _content_tokens(str(reference))
    if not ref_tokens:
        return None
    if not pred_tokens:
        return 0.0

    pred_counts: dict[str, int] = {}
    for t in pred_tokens:
        pred_counts[t] = pred_counts.get(t, 0) + 1
    ref_counts: dict[str, int] = {}
    for t in ref_tokens:
        ref_counts[t] = ref_counts.get(t, 0) + 1

    overlap = sum(min(pred_counts[t], ref_counts[t]) for t in pred_counts if t in ref_counts)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float | None:
    """Compute cosine similarity between two equal-length vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return None
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return None
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


@dataclass(frozen=True)
class FaithfulnessHeuristicResult:
    """Deterministic lexical citation-support breakdown (NOT full NLI entailment)."""

    score: float | None
    total_sentences: int
    supported_sentences: int
    uncited_sentences: int
    unsupported_sentences: int
    limitations: str = (
        "Lexical token-overlap proxy only; may under-score valid paraphrases "
        "and cannot detect logical negations or subtle semantic inversions."
    )


def heuristic_citation_faithfulness(
    answer_text: str,
    source_map: dict[str, RetrievedPassage],
    *,
    min_token_overlap: float = 0.25,
) -> FaithfulnessHeuristicResult:
    """Measure fraction of answer sentences citing a valid source with lexical grounding."""
    if not answer_text or not answer_text.strip() or not source_map:
        return FaithfulnessHeuristicResult(
            score=None,
            total_sentences=0,
            supported_sentences=0,
            uncited_sentences=0,
            unsupported_sentences=0,
        )

    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer_text.strip()) if s.strip()]
    # Ignore pure boilerplate lines that carry no content tokens.
    sentences = [s for s in raw_sentences if _content_tokens(s)]
    if not sentences:
        return FaithfulnessHeuristicResult(
            score=None,
            total_sentences=0,
            supported_sentences=0,
            uncited_sentences=0,
            unsupported_sentences=0,
        )

    # Allow document-level fallback pool only when citations are attached anywhere in the answer;
    # prefer exact per-sentence cited passage(s) first.
    all_valid_labels = [lbl for lbl in extract_cited_labels(answer_text) if lbl in source_map]
    all_cited_tokens: set[str] = set()
    for lbl in all_valid_labels:
        all_cited_tokens.update(_content_tokens(source_map[lbl].text))

    supported = 0
    uncited = 0
    unsupported = 0

    for sentence in sentences:
        sent_tokens = _content_tokens(sentence)
        sent_labels = [lbl for lbl in extract_cited_labels(sentence) if lbl in source_map]
        if sent_labels:
            cited_pool: set[str] = set()
            for lbl in sent_labels:
                cited_pool.update(_content_tokens(source_map[lbl].text))
        elif all_cited_tokens:
            # Answer has valid citations overall (e.g., placed at end of paragraph).
            cited_pool = all_cited_tokens
        else:
            uncited += 1
            continue

        overlap = sum(1 for t in sent_tokens if t in cited_pool) / len(sent_tokens)
        if overlap >= min_token_overlap:
            supported += 1
        else:
            unsupported += 1

    return FaithfulnessHeuristicResult(
        score=round(supported / len(sentences), 4),
        total_sentences=len(sentences),
        supported_sentences=supported,
        uncited_sentences=uncited,
        unsupported_sentences=unsupported,
    )


_JUDGE_SYSTEM_PROMPT = """You are a strict, impartial RAG evaluation judge.
Score the candidate answer strictly against the provided context and question.
Return ONLY a JSON object with exact keys:
- "faithfulness": number in [0.0, 1.0] (1.0 = every claim directly supported by context; 0.5 = partially supported; 0.0 = fabricated or contradicts context)
- "answer_relevancy": number in [0.0, 1.0] (1.0 = directly and completely answers the question; 0.5 = partial; 0.0 = off-topic)
- "rationale": one concise sentence explaining the scores
Do NOT include markdown fences or any extra text."""


@dataclass(frozen=True)
class LLMJudgeResult:
    """Automated LLM-as-judge evaluation output (never a calibrated probability)."""

    status: str  # "ok" | "parse_error" | "error"
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    rationale: str = ""
    evaluator_model: str = ""
    evaluator_type: str = "automated_llm_judge"
    raw_output: str = ""
    warnings: list[str] = field(default_factory=list)


def parse_judge_json(raw_text: str) -> tuple[float | None, float | None, str, str]:
    """Strictly parse judge JSON without fabricating missing scores."""
    match = _JSON_OBJ_RE.search(raw_text or "")
    if not match:
        return None, None, "", "parse_error"
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, None, "", "parse_error"
    if not isinstance(parsed, dict):
        return None, None, "", "parse_error"

    def _valid_unit_score(val: Any) -> float | None:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        fval = float(val)
        if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
            return None
        return round(fval, 4)

    faith = _valid_unit_score(parsed.get("faithfulness"))
    rel = _valid_unit_score(parsed.get("answer_relevancy"))
    rationale = str(parsed.get("rationale", "")).strip()
    if faith is None or rel is None:
        return faith, rel, rationale, "parse_error"
    return faith, rel, rationale, "ok"


def score_with_llm_judge(
    *,
    llm_provider: LLMProvider,
    question: str,
    passages: list[RetrievedPassage],
    answer: str,
) -> LLMJudgeResult:
    """Run automated LLM-as-judge scoring for faithfulness and answer relevancy."""
    if not passages or not answer.strip():
        return LLMJudgeResult(
            status="skipped_empty_input",
            evaluator_model=llm_provider.model_name,
            warnings=["Skipped judge because context or answer was empty."],
        )

    context = "\n\n---\n\n".join(p.text.strip() for p in passages)
    user_prompt = (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question.strip()}\n\n"
        f"CANDIDATE ANSWER:\n{answer.strip()}"
    )
    try:
        resp = llm_provider.generate(
            [
                LLMMessage(role="system", content=_JUDGE_SYSTEM_PROMPT),
                LLMMessage(role="user", content=user_prompt),
            ],
            temperature=0.0,
            max_tokens=160,
        )
    except Exception as exc:
        return LLMJudgeResult(
            status="error",
            evaluator_model=llm_provider.model_name,
            warnings=[f"Judge invocation failed: {exc}"],
        )

    faith, rel, rationale, parse_status = parse_judge_json(resp.content)
    warnings: list[str] = []
    if parse_status != "ok":
        warnings.append("Judge output was malformed JSON or had out-of-range scores.")
    return LLMJudgeResult(
        status=parse_status,
        faithfulness=faith,
        answer_relevancy=rel,
        rationale=rationale,
        evaluator_model=resp.model_name,
        raw_output=resp.content,
        warnings=warnings,
    )
