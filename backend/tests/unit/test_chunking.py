"""Unit tests for tokenizer-aware semantic chunking."""

from __future__ import annotations

import pytest

from app.ai_engine.chunking.tokenizer_chunker import (
    ChunkingConfig,
    TokenizerAwareChunker,
)
from app.domain.entities.document import ExtractedUnit, SourceType
from tests.conftest import FakeWordTokenizer


def _unit(
    text: str,
    *,
    source_type: SourceType = SourceType.PDF,
    page_number: int | None = 1,
    paragraph_index: int | None = None,
    line_range: tuple[int, int] | None = None,
    section_heading: str | None = "Intro",
) -> ExtractedUnit:
    return ExtractedUnit(
        document_id="doc-1",
        document_name="sample." + source_type.value,
        source_type=source_type,
        text=text,
        extraction_method="test",
        page_number=page_number,
        paragraph_index=paragraph_index,
        line_range=line_range,
        section_heading=section_heading,
    )


def test_chunk_config_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError, match="overlap_tokens"):
        ChunkingConfig(target_chunk_tokens=100, overlap_tokens=100)


def test_chunks_respect_hard_sequence_length_limit() -> None:
    tokenizer = FakeWordTokenizer(max_seq_length=60, special_tokens_count=2)
    chunker = TokenizerAwareChunker(
        tokenizer,
        ChunkingConfig(target_chunk_tokens=45, overlap_tokens=10, max_seq_tokens=60),
    )
    long_text = " ".join(f"word{i}" for i in range(250))
    chunks = chunker.chunk_units([_unit(long_text)], collection_id="col-1")

    assert len(chunks) > 1
    assert all(c.total_token_count <= 60 for c in chunks)
    assert all(c.token_count == len(tokenizer.encode(c.text)) for c in chunks)
    assert all(c.total_token_count == c.token_count + 2 for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunks_include_token_overlap_between_adjacent_chunks() -> None:
    tokenizer = FakeWordTokenizer(max_seq_length=512, special_tokens_count=2)
    chunker = TokenizerAwareChunker(
        tokenizer,
        ChunkingConfig(target_chunk_tokens=30, overlap_tokens=8, max_seq_tokens=512),
    )
    sentences = " ".join(f"Sentence{i} has tokenA tokenB tokenC." for i in range(15))
    chunks = chunker.chunk_units([_unit(sentences)], collection_id="col-1")

    assert len(chunks) >= 2
    tail_tokens = chunks[0].text.split()[-8:]
    head_tokens = chunks[1].text.split()[:12]
    assert any(t in head_tokens for t in tail_tokens)


def test_empty_and_whitespace_units_produce_no_chunks() -> None:
    tokenizer = FakeWordTokenizer()
    chunker = TokenizerAwareChunker(tokenizer)
    chunks = chunker.chunk_units(
        [_unit(""), _unit("   \n\t  ")],
        collection_id="col-1",
    )
    assert chunks == []


def test_section_and_page_boundaries_are_not_mixed() -> None:
    tokenizer = FakeWordTokenizer()
    chunker = TokenizerAwareChunker(
        tokenizer,
        ChunkingConfig(target_chunk_tokens=380, overlap_tokens=60, max_seq_tokens=512),
    )
    units = [
        _unit("Alpha content on page one.", page_number=1, section_heading="Method"),
        _unit("Beta content on page two.", page_number=2, section_heading="Results"),
    ]
    chunks = chunker.chunk_units(units, collection_id="col-1")

    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[0].section_heading == "Method"
    assert chunks[1].page_number == 2
    assert chunks[1].section_heading == "Results"


def test_docx_and_txt_source_location_never_invents_page_number() -> None:
    tokenizer = FakeWordTokenizer()
    chunker = TokenizerAwareChunker(tokenizer)

    docx_chunks = chunker.chunk_units(
        [
            _unit(
                "DOCX paragraph text.",
                source_type=SourceType.DOCX,
                page_number=None,
                paragraph_index=4,
                section_heading="Overview",
            )
        ],
        collection_id="col-1",
    )
    docx_loc = docx_chunks[0].to_source_location()
    assert "page_number" not in docx_loc
    assert docx_loc["paragraph_index"] == 4
    assert docx_loc["section_heading"] == "Overview"

    txt_chunks = chunker.chunk_units(
        [
            _unit(
                "TXT paragraph text.",
                source_type=SourceType.TXT,
                page_number=None,
                paragraph_index=2,
                line_range=(5, 7),
                section_heading="Metrics",
            )
        ],
        collection_id="col-1",
    )
    txt_loc = txt_chunks[0].to_source_location()
    assert "page_number" not in txt_loc
    assert txt_loc["paragraph_index"] == 2
    assert txt_loc["line_range"] == [5, 7]
