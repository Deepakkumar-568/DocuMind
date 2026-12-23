"""Dependency-free custom retrieval metrics: Recall@K, Precision@K, and MRR.

Evaluating retrieval independently from generation exposes whether answer
errors originate from missing context (retrieval) or ignoring valid context
(generation).
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from typing import Any

from app.ai_engine.retrieval.semantic_retriever import RetrievedPassage

_WS_RE = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def passage_matches_any_snippet(passage_text: str, relevant_snippets: list[str]) -> bool:
    """Return True if a retrieved chunk contains any ground-truth passage snippet."""
    norm_text = _norm(passage_text)
    return any(_norm(snippet) in norm_text for snippet in relevant_snippets if snippet.strip())


def doc_recall_at_k(retrieved_docs: list[str], expected_docs: list[str], k: int) -> float:
    """Fraction of unique expected source documents present in the top-K chunks."""
    if not expected_docs:
        return 0.0
    expected_set = set(expected_docs)
    top_docs = set(retrieved_docs[:k])
    return len(expected_set & top_docs) / len(expected_set)


def passage_recall_at_k(
    retrieved_texts: list[str],
    relevant_snippets: list[str],
    k: int,
) -> float:
    """Fraction of ground-truth snippet strings found inside top-K retrieved texts."""
    if not relevant_snippets:
        return 0.0
    top_norm = [_norm(t) for t in retrieved_texts[:k]]
    hits = sum(
        1
        for snippet in relevant_snippets
        if any(_norm(snippet) in chunk_text for chunk_text in top_norm)
    )
    return hits / len(relevant_snippets)


def precision_at_k(
    passages: list[RetrievedPassage],
    expected_docs: list[str],
    relevant_snippets: list[str],
    k: int,
) -> float:
    """Fraction of top-K retrieved chunks that are relevant.

    A chunk counts as relevant if it contains any expected snippet OR belongs
    to an expected source document when no snippet match applies? We track
    strict passage-level precision using snippet match (`relevant_snippets`)
    and separately expose document-level precision via doc checks.
    """
    top = passages[:k]
    if not top:
        return 0.0
    if relevant_snippets:
        relevant_count = sum(
            1 for p in top if passage_matches_any_snippet(p.text, relevant_snippets)
        )
    else:
        expected_set = set(expected_docs)
        relevant_count = sum(
            1 for p in top if str(p.source_location.get("document_name", "")) in expected_set
        )
    return relevant_count / len(top)


def document_precision_at_k(
    retrieved_docs: list[str],
    expected_docs: list[str],
    k: int,
) -> float:
    """Fraction of top-K chunks originating from one of the expected documents."""
    top = retrieved_docs[:k]
    if not top:
        return 0.0
    expected_set = set(expected_docs)
    return sum(1 for doc in top if doc in expected_set) / len(top)


def reciprocal_rank(
    passages: list[RetrievedPassage],
    relevant_snippets: list[str],
) -> float:
    """1 / rank of the first retrieved passage matching any ground-truth snippet."""
    for idx, passage in enumerate(passages, start=1):
        if passage_matches_any_snippet(passage.text, relevant_snippets):
            return 1.0 / idx
    return 0.0


@dataclass(frozen=True)
class QueryEvalResult:
    """Per-question evaluation diagnostics."""

    question_id: str
    category: str
    answerability_status: str
    latency_ms: float
    top1_score: float | None
    retrieved_sources: list[str]
    doc_recall_at_k: dict[int, float] = field(default_factory=dict)
    passage_recall_at_k: dict[int, float] = field(default_factory=dict)
    passage_precision_at_k: dict[int, float] = field(default_factory=dict)
    doc_precision_at_k: dict[int, float] = field(default_factory=dict)
    mrr: float | None = None


def evaluate_retrieval_dataset(
    *,
    dataset: dict[str, Any],
    retriever: Any,
    k_values: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """Run all dataset questions through `retriever` and aggregate metrics."""
    max_k = max(k_values)
    per_query: list[QueryEvalResult] = []
    answerable_results: list[QueryEvalResult] = []
    unanswerable_scores: list[float] = []
    answerable_top1_scores: list[float] = []
    latencies: list[float] = []

    for item in dataset["questions"]:
        response = retriever.retrieve(item["question"], top_k=max_k)
        passages: list[RetrievedPassage] = response.passages
        retrieved_docs = [str(p.source_location.get("document_name", "")) for p in passages]
        retrieved_texts = [p.text for p in passages]
        top1_score = passages[0].score if passages else None
        latencies.append(response.retrieval_latency_ms)

        if item["answerability_status"] == "unanswerable":
            if top1_score is not None:
                unanswerable_scores.append(top1_score)
            per_query.append(
                QueryEvalResult(
                    question_id=item["question_id"],
                    category=item["category"],
                    answerability_status="unanswerable",
                    latency_ms=response.retrieval_latency_ms,
                    top1_score=round(top1_score, 4) if top1_score is not None else None,
                    retrieved_sources=retrieved_docs,
                )
            )
            continue

        expected_docs: list[str] = item["expected_sources"]
        relevant_snippets: list[str] = item["relevant_passages"]
        if top1_score is not None:
            answerable_top1_scores.append(top1_score)

        doc_rec = {k: doc_recall_at_k(retrieved_docs, expected_docs, k) for k in k_values}
        pas_rec = {k: passage_recall_at_k(retrieved_texts, relevant_snippets, k) for k in k_values}
        pas_prec = {k: precision_at_k(passages, expected_docs, relevant_snippets, k) for k in k_values}
        doc_prec = {k: document_precision_at_k(retrieved_docs, expected_docs, k) for k in k_values}
        rr = reciprocal_rank(passages, relevant_snippets)

        q_res = QueryEvalResult(
            question_id=item["question_id"],
            category=item["category"],
            answerability_status="answerable",
            latency_ms=response.retrieval_latency_ms,
            top1_score=round(top1_score, 4) if top1_score is not None else None,
            retrieved_sources=retrieved_docs,
            doc_recall_at_k=doc_rec,
            passage_recall_at_k=pas_rec,
            passage_precision_at_k=pas_prec,
            doc_precision_at_k=doc_prec,
            mrr=rr,
        )
        per_query.append(q_res)
        answerable_results.append(q_res)

    n_ans = len(answerable_results)
    summary: dict[str, Any] = {
        "total_questions": len(per_query),
        "answerable_questions": n_ans,
        "unanswerable_questions": len(per_query) - n_ans,
        "avg_retrieval_latency_ms": round(statistics.fmean(latencies), 2) if latencies else 0.0,
        "max_retrieval_latency_ms": round(max(latencies), 2) if latencies else 0.0,
        "doc_recall_at_k": {
            f"@{k}": round(
                statistics.fmean(r.doc_recall_at_k[k] for r in answerable_results), 4
            )
            for k in k_values
        }
        if n_ans
        else {},
        "passage_recall_at_k": {
            f"@{k}": round(
                statistics.fmean(r.passage_recall_at_k[k] for r in answerable_results), 4
            )
            for k in k_values
        }
        if n_ans
        else {},
        "passage_precision_at_k": {
            f"@{k}": round(
                statistics.fmean(r.passage_precision_at_k[k] for r in answerable_results), 4
            )
            for k in k_values
        }
        if n_ans
        else {},
        "doc_precision_at_k": {
            f"@{k}": round(
                statistics.fmean(r.doc_precision_at_k[k] for r in answerable_results), 4
            )
            for k in k_values
        }
        if n_ans
        else {},
        "mrr": round(
            statistics.fmean(r.mrr for r in answerable_results if r.mrr is not None), 4
        )
        if n_ans
        else 0.0,
        "score_distribution": {
            "answerable_top1_mean": round(statistics.fmean(answerable_top1_scores), 4)
            if answerable_top1_scores
            else None,
            "answerable_top1_min": round(min(answerable_top1_scores), 4)
            if answerable_top1_scores
            else None,
            "unanswerable_top1_mean": round(statistics.fmean(unanswerable_scores), 4)
            if unanswerable_scores
            else None,
            "unanswerable_top1_max": round(max(unanswerable_scores), 4)
            if unanswerable_scores
            else None,
        },
    }

    # Breakdown by category helps spot where dense search struggles (e.g., cross_document).
    by_category: dict[str, dict[str, Any]] = {}
    categories = sorted({r.category for r in answerable_results})
    for cat in categories:
        cat_rows = [r for r in answerable_results if r.category == cat]
        by_category[cat] = {
            "count": len(cat_rows),
            "doc_recall@5": round(
                statistics.fmean(r.doc_recall_at_k.get(5, r.doc_recall_at_k[max_k]) for r in cat_rows),
                4,
            ),
            "passage_recall@5": round(
                statistics.fmean(
                    r.passage_recall_at_k.get(5, r.passage_recall_at_k[max_k]) for r in cat_rows
                ),
                4,
            ),
            "mrr": round(
                statistics.fmean(r.mrr for r in cat_rows if r.mrr is not None), 4
            ),
        }

    return {
        "summary": summary,
        "by_category": by_category,
        "per_query": [
            {
                "question_id": r.question_id,
                "category": r.category,
                "answerability_status": r.answerability_status,
                "latency_ms": r.latency_ms,
                "top1_score": r.top1_score,
                "retrieved_sources": r.retrieved_sources,
                "doc_recall_at_k": {f"@{k}": round(v, 4) for k, v in r.doc_recall_at_k.items()},
                "passage_recall_at_k": {
                    f"@{k}": round(v, 4) for k, v in r.passage_recall_at_k.items()
                },
                "passage_precision_at_k": {
                    f"@{k}": round(v, 4) for k, v in r.passage_precision_at_k.items()
                },
                "mrr": round(r.mrr, 4) if r.mrr is not None else None,
            }
            for r in per_query
        ],
    }
