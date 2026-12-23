"""Unit tests for Phase 7 evaluation metrics, validation, judge parsing, and benchmarks."""

from __future__ import annotations

import math

from app.ai_engine.evaluation.benchmark import compute_latency_summary
from app.ai_engine.evaluation.generation_metrics import (
    context_precision_at_k,
    cosine_similarity,
    heuristic_citation_faithfulness,
    parse_judge_json,
    score_with_llm_judge,
    token_f1_score,
    validate_eval_record,
)
from app.ai_engine.retrieval.semantic_retriever import RetrievedPassage
from tests.conftest import FakeLLMProvider


def _p(rank: int, chunk_id: str, text: str) -> RetrievedPassage:
    return RetrievedPassage(
        rank=rank,
        chunk_id=chunk_id,
        document_id=f"d{rank}",
        collection_id="col",
        text=text,
        score=0.9 - rank * 0.1,
        source_location={"document_name": "paper.pdf", "page_number": rank},
    )


def test_context_precision_at_k_matches_hand_calculated_ap() -> None:
    passages = [
        _p(1, "c1", "Irrelevant preamble text."),
        _p(2, "c2", "Encoder has 6 identical layers."),
        _p(3, "c3", "Noise chunk."),
        _p(4, "c4", "Decoder also has 6 identical layers."),
    ]
    # Relevant at ranks 2 and 4 -> P@2 = 1/2, P@4 = 2/4 = 0.5 -> AP = (0.5 + 0.5) / 2 = 0.5
    cp = context_precision_at_k(
        passages,
        ["6 identical layers"],
        k=4,
    )
    assert math.isclose(cp, 0.5, rel_tol=1e-6)

    # First rank relevant only -> P@1 = 1/1 -> AP = 1.0
    assert context_precision_at_k([passages[1], passages[0]], ["6 identical layers"], k=2) == 1.0
    # Zero hits -> 0.0
    assert context_precision_at_k([passages[0]], ["nonexistent snippet"], k=5) == 0.0


def test_token_f1_and_missing_reference_return_none() -> None:
    assert token_f1_score("six layers", None) is None
    assert token_f1_score("six layers", "   ") is None
    assert token_f1_score("", "six encoder layers") == 0.0
    assert math.isclose(
        token_f1_score("encoder has 6 layers", "encoder stack has 6 identical layers") or 0.0,
        2 * (1.0 * 0.6) / (1.0 + 0.6),
        rel_tol=1e-6,
    )
    assert math.isclose(cosine_similarity([1.0, 0.0], [1.0, 0.0]) or 0.0, 1.0, rel_tol=1e-6)
    assert cosine_similarity([1.0], [1.0, 0.0]) is None
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) is None


def test_heuristic_faithfulness_distinguishes_supported_uncited_and_unsupported() -> None:
    source_map = {
        "S1": _p(1, "c1", "Transformer encoder contains 6 identical layers using scaled dot-product attention."),
    }
    res_ok = heuristic_citation_faithfulness(
        "The Transformer encoder contains 6 identical layers [S1].",
        source_map,
    )
    assert res_ok.score == 1.0
    assert res_ok.supported_sentences == 1
    assert res_ok.uncited_sentences == 0

    res_uncited = heuristic_citation_faithfulness(
        "The Transformer encoder contains 6 identical layers.",
        source_map,
    )
    assert res_uncited.score == 0.0
    assert res_uncited.uncited_sentences == 1

    res_unsupported = heuristic_citation_faithfulness(
        "Quantum penguins teleport across Neptune [S1].",
        source_map,
    )
    assert res_unsupported.score == 0.0
    assert res_unsupported.unsupported_sentences == 1

    res_empty = heuristic_citation_faithfulness("", source_map)
    assert res_empty.score is None


def test_parse_judge_json_handles_valid_malformed_and_out_of_range() -> None:
    faith, rel, rat, status = parse_judge_json(
        '{"faithfulness": 1.0, "answer_relevancy": 0.5, "rationale": "Partially covered."}'
    )
    assert status == "ok"
    assert faith == 1.0
    assert rel == 0.5
    assert rat == "Partially covered."

    # Malformed text must NEVER fabricate scores.
    f2, r2, _, s2 = parse_judge_json("I think it is pretty good!")
    assert s2 == "parse_error"
    assert f2 is None and r2 is None

    # Out-of-range scores must be rejected as parse_error.
    f3, r3, _, s3 = parse_judge_json('{"faithfulness": 1.5, "answer_relevancy": -0.2}')
    assert s3 == "parse_error"
    assert f3 is None and r3 is None

    # Booleans must NOT pass isinstance(val, (int, float)).
    f4, r4, _, s4 = parse_judge_json('{"faithfulness": true, "answer_relevancy": false}')
    assert s4 == "parse_error"
    assert f4 is None and r4 is None


def test_score_with_llm_judge_skips_empty_input() -> None:
    llm = FakeLLMProvider('{"faithfulness": 1.0, "answer_relevancy": 1.0, "rationale": "ok"}')
    skipped = score_with_llm_judge(llm_provider=llm, question="Q?", passages=[], answer="A")
    assert skipped.status == "skipped_empty_input"
    assert llm.calls == []

    ok = score_with_llm_judge(llm_provider=llm, question="Q?", passages=[_p(1, "c1", "Text.")], answer="A")
    assert ok.status == "ok"
    assert ok.evaluator_type == "automated_llm_judge"
    assert ok.faithfulness == 1.0


def test_validate_eval_record_catches_malformed_and_invalid_unanswerable() -> None:
    ok_ans, errs = validate_eval_record(
        {
            "question_id": "q1",
            "question": "What?",
            "category": "direct_factual",
            "answerability_status": "answerable",
            "expected_sources": ["a.pdf"],
            "relevant_passages": ["fact"],
        }
    )
    assert ok_ans is True and errs == []

    bad_unans, errs2 = validate_eval_record(
        {
            "question_id": "q2",
            "question": "Unknown?",
            "category": "unanswerable",
            "answerability_status": "unanswerable",
            "expected_sources": ["a.pdf"],
            "relevant_passages": ["should be empty"],
        }
    )
    assert bad_unans is False
    assert "unanswerable_has_expected_sources" in errs2
    assert "unanswerable_has_relevant_passages" in errs2

    bad_type, errs3 = validate_eval_record("not a dict")
    assert bad_type is False and errs3 == ["record_not_dict"]


def test_compute_latency_summary_handles_empty_and_percentiles() -> None:
    assert compute_latency_summary([])["mean_ms"] is None
    stats = compute_latency_summary([10.0, 20.0, 30.0, 40.0, 50.0])
    assert stats["count"] == 5
    assert stats["mean_ms"] == 30.0
    assert stats["p50_ms"] == 30.0
    assert stats["min_ms"] == 10.0
    assert stats["max_ms"] == 50.0
    assert stats["p95_ms"] == 48.0
