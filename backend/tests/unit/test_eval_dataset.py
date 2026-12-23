"""Integrity tests guaranteeing the curated evaluation dataset is grounded in real corpus text."""

from __future__ import annotations

import json
import re
from pathlib import Path

from app.ai_engine.extraction.factory import get_extractor
from app.domain.entities.document import SourceType

ROOT_DIR = Path(__file__).resolve().parents[3]
DATASET_PATH = ROOT_DIR / "evaluation" / "datasets" / "documind_eval_v1.json"
SAMPLE_DIR = ROOT_DIR / "data" / "sample_documents"

_REQUIRED_CATEGORIES = {
    "direct_factual",
    "semantic",
    "multi_passage",
    "cross_document",
    "section_specific",
    "unanswerable",
}


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def test_evaluation_dataset_schema_and_grounding() -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    questions = dataset["questions"]

    assert 30 <= len(questions) <= 50
    ids = [q["question_id"] for q in questions]
    assert len(ids) == len(set(ids))

    categories_seen = {q["category"] for q in questions}
    assert categories_seen == _REQUIRED_CATEGORIES

    # Extract actual text of every sample document once so we can verify quotes verbatim.
    corpus_text_by_name: dict[str, str] = {}
    for filename in dataset["corpus_documents"]:
        path = SAMPLE_DIR / filename
        assert path.exists(), f"Missing sample document: {filename}"
        source_type = SourceType(path.suffix.lstrip(".").lower())
        result = get_extractor(source_type).extract(
            path.read_bytes(),
            document_id=filename,
            document_name=filename,
        )
        corpus_text_by_name[filename] = _normalize_ws(" ".join(u.text for u in result.units))

    for item in questions:
        if item["category"] == "unanswerable":
            assert item["answerability_status"] == "unanswerable"
            assert item["expected_sources"] == []
            assert item["expected_locations"] == []
            assert item["relevant_passages"] == []
            assert item["reference_answer"] is None
        else:
            assert item["answerability_status"] == "answerable"
            assert item["reference_answer"]
            assert item["expected_sources"]
            assert item["expected_locations"]
            assert item["relevant_passages"]
            if item["category"] == "cross_document":
                assert len(set(item["expected_sources"])) >= 2, (
                    f"{item['question_id']} is marked cross_document but lists <2 sources"
                )
            combined_expected_text = " ".join(
                corpus_text_by_name[src] for src in item["expected_sources"]
            )
            for snippet in item["relevant_passages"]:
                assert _normalize_ws(snippet) in combined_expected_text, (
                    f"{item['question_id']}: snippet not found verbatim in {item['expected_sources']}: {snippet!r}"
                )
