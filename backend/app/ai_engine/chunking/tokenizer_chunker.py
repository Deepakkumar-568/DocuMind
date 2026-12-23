"""Tokenizer-aware semantic chunker bounded by the embedding model's token limit.

For `BAAI/bge-small-en-v1.5`, the hard maximum sequence length is 512 tokens
including special tokens ([CLS] and [SEP]). This chunker always counts tokens
using the embedding model's own tokenizer rather than character counts or
unrelated tokenizers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol
from uuid import uuid4

from app.ai_engine.preprocessing.text_cleaner import clean_text
from app.domain.entities.document import Chunk, ExtractedUnit

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")


class TextTokenizer(Protocol):
    """Minimal tokenizer interface so chunking stays decoupled from HF/PyTorch."""

    @property
    def max_seq_length(self) -> int:
        """Maximum sequence length accepted by the embedding model (incl. special tokens)."""

    @property
    def special_tokens_count(self) -> int:
        """Number of special tokens added per single sequence (e.g., 2 for [CLS]+[SEP])."""

    def encode(self, text: str) -> list[int]:
        """Encode text into content token IDs (excluding special tokens)."""

    def decode(self, token_ids: list[int]) -> str:
        """Decode content token IDs back into readable text."""

    def count_total_tokens(self, text: str) -> int:
        """Count total tokens INCLUDING special tokens sent to the embedding model."""


class HuggingFaceTokenizer:
    """Adapter wrapping the real Hugging Face tokenizer for an embedding model."""

    def __init__(self, model_name: str, *, max_seq_length: int | None = None) -> None:
        from transformers import AutoTokenizer

        self.model_name = model_name
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        inferred_max = getattr(self._tokenizer, "model_max_length", 512)
        # Some HF tokenizers advertise huge sentinel integers when unconstrained.
        if inferred_max is None or inferred_max > 100_000:
            inferred_max = 512
        self._max_seq_length = min(max_seq_length, inferred_max) if max_seq_length else inferred_max
        self._special_tokens_count = self._tokenizer.num_special_tokens_to_add(pair=False)

    @property
    def max_seq_length(self) -> int:
        return self._max_seq_length

    @property
    def special_tokens_count(self) -> int:
        return self._special_tokens_count

    def encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def decode(self, token_ids: list[int]) -> str:
        return str(self._tokenizer.decode(token_ids, skip_special_tokens=True)).strip()

    def count_total_tokens(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=True))


@dataclass(frozen=True)
class ChunkingConfig:
    """Validated token-budget configuration for semantic chunking."""

    target_chunk_tokens: int = 380
    overlap_tokens: int = 60
    max_seq_tokens: int = 512

    def __post_init__(self) -> None:
        if self.target_chunk_tokens <= 0:
            raise ValueError("target_chunk_tokens must be positive.")
        if self.overlap_tokens < 0:
            raise ValueError("overlap_tokens cannot be negative.")
        if self.overlap_tokens >= self.target_chunk_tokens:
            raise ValueError("overlap_tokens must be less than target_chunk_tokens.")
        if self.max_seq_tokens <= 0:
            raise ValueError("max_seq_tokens must be positive.")


def _split_into_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(text) if p.strip()]


def _split_into_sentences(text: str) -> list[str]:
    # Collapse single internal line breaks inside a paragraph before splitting sentences.
    flattened = re.sub(r"\s*\n\s*", " ", text).strip()
    if not flattened:
        return []
    parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(flattened) if s.strip()]
    return parts if parts else [flattened]


class TokenizerAwareChunker:
    """Split extracted document units into overlapping, model-safe chunks.

    Splitting hierarchy:
    1. Never mix units with different `section_heading` or `page_number`.
    2. Prefer paragraph boundaries first.
    3. Fall back to sentence boundaries for long paragraphs.
    4. Fall back to sliding token-window slicing for oversized single sentences.
    5. Verify `count_total_tokens(chunk_text) <= max_seq_length` on every chunk.
    """

    def __init__(self, tokenizer: TextTokenizer, config: ChunkingConfig | None = None) -> None:
        self._tokenizer = tokenizer
        self._config = config or ChunkingConfig()
        effective_max = min(self._config.max_seq_tokens, tokenizer.max_seq_length)
        self._max_seq_tokens = effective_max
        self._max_content_tokens = effective_max - tokenizer.special_tokens_count
        if self._max_content_tokens <= 0:
            raise ValueError("max_seq_tokens must exceed special_tokens_count.")
        self._target_content_tokens = min(
            self._config.target_chunk_tokens, self._max_content_tokens
        )
        self._overlap_tokens = min(
            self._config.overlap_tokens, max(0, self._target_content_tokens - 1)
        )

    def _safe_slice_tokens(self, text: str, max_tokens: int) -> list[str]:
        """Slice an oversized span into token-bounded windows with overlap."""
        token_ids = self._tokenizer.encode(text)
        if not token_ids:
            return []
        stride = max(1, max_tokens - self._overlap_tokens)
        windows: list[str] = []
        start = 0
        while start < len(token_ids):
            window_ids = token_ids[start : start + max_tokens]
            decoded = self._tokenizer.decode(window_ids).strip()
            if decoded:
                windows.append(decoded)
            if start + max_tokens >= len(token_ids):
                break
            start += stride
        return windows

    def _expand_to_segments(self, text: str) -> list[str]:
        """Break unit text into segments guaranteed to fit inside `_target_content_tokens`."""
        segments: list[str] = []
        for paragraph in _split_into_paragraphs(text):
            if len(self._tokenizer.encode(paragraph)) <= self._target_content_tokens:
                segments.append(paragraph)
                continue
            for sentence in _split_into_sentences(paragraph):
                if len(self._tokenizer.encode(sentence)) <= self._target_content_tokens:
                    segments.append(sentence)
                else:
                    segments.extend(self._safe_slice_tokens(sentence, self._target_content_tokens))
        return segments

    def _extract_overlap_tail(self, text: str) -> str:
        """Return up to `overlap_tokens` from the end of `text`."""
        if self._overlap_tokens <= 0:
            return ""
        token_ids = self._tokenizer.encode(text)
        if not token_ids:
            return ""
        tail_ids = token_ids[-self._overlap_tokens :]
        return self._tokenizer.decode(tail_ids).strip()

    def _enforce_hard_cap(self, text: str) -> str:
        """Guarantee `count_total_tokens(text) <= _max_seq_tokens`."""
        if self._tokenizer.count_total_tokens(text) <= self._max_seq_tokens:
            return text
        # Trim content tokens cleanly if joining introduced extra WordPiece merges.
        token_ids = self._tokenizer.encode(text)[: self._max_content_tokens]
        trimmed = self._tokenizer.decode(token_ids).strip()
        while trimmed and self._tokenizer.count_total_tokens(trimmed) > self._max_seq_tokens:
            token_ids = token_ids[:-1]
            trimmed = self._tokenizer.decode(token_ids).strip()
        return trimmed

    def chunk_units(
        self,
        units: list[ExtractedUnit],
        *,
        collection_id: str,
    ) -> list[Chunk]:
        """Convert extracted units into bounded `Chunk` objects preserving metadata."""
        chunks: list[Chunk] = []
        chunk_index = 0

        def _emit(text: str, anchor: ExtractedUnit) -> None:
            nonlocal chunk_index
            cleaned = text.strip()
            if not cleaned:
                return
            bounded = self._enforce_hard_cap(cleaned)
            if not bounded:
                return
            content_tokens = len(self._tokenizer.encode(bounded))
            total_tokens = self._tokenizer.count_total_tokens(bounded)
            if content_tokens == 0:
                return
            if total_tokens > self._max_seq_tokens:
                raise ValueError(
                    f"Chunk exceeds max sequence length ({total_tokens} > {self._max_seq_tokens})."
                )
            chunks.append(
                Chunk(
                    chunk_id=f"{anchor.document_id}:{chunk_index}:{uuid4().hex[:8]}",
                    document_id=anchor.document_id,
                    collection_id=collection_id,
                    chunk_index=chunk_index,
                    text=bounded,
                    token_count=content_tokens,
                    total_token_count=total_tokens,
                    source_type=anchor.source_type,
                    document_name=anchor.document_name,
                    extraction_method=anchor.extraction_method,
                    page_number=anchor.page_number,
                    paragraph_index=anchor.paragraph_index,
                    line_range=anchor.line_range,
                    section_heading=anchor.section_heading,
                )
            )
            chunk_index += 1

        # Group contiguous units sharing the same section heading and page number
        # so chunks never blend unrelated sections or misreport PDF page numbers.
        buffer_parts: list[str] = []
        anchor_unit: ExtractedUnit | None = None
        current_key: tuple[str | None, int | None] | None = None

        def _flush(*, apply_overlap: bool) -> str:
            nonlocal buffer_parts
            if not buffer_parts or anchor_unit is None:
                buffer_parts = []
                return ""
            combined = "\n\n".join(buffer_parts).strip()
            _emit(combined, anchor_unit)
            overlap = self._extract_overlap_tail(combined) if apply_overlap else ""
            buffer_parts = []
            return overlap

        for unit in units:
            cleaned_unit = clean_text(unit.text)
            if not cleaned_unit:
                continue

            group_key = (unit.section_heading, unit.page_number)
            if current_key is not None and group_key != current_key:
                _flush(apply_overlap=False)
                anchor_unit = None

            current_key = group_key
            if anchor_unit is None:
                anchor_unit = unit

            segments = self._expand_to_segments(cleaned_unit)
            for seg in segments:
                candidate_parts = [*buffer_parts, seg]
                candidate_text = "\n\n".join(candidate_parts)
                candidate_tokens = len(self._tokenizer.encode(candidate_text))

                if buffer_parts and candidate_tokens > self._target_content_tokens:
                    overlap_text = _flush(apply_overlap=True)
                    anchor_unit = unit
                    if overlap_text:
                        with_overlap = f"{overlap_text}\n\n{seg}"
                        if len(self._tokenizer.encode(with_overlap)) <= self._target_content_tokens:
                            buffer_parts = [overlap_text, seg]
                        else:
                            buffer_parts = [seg]
                    else:
                        buffer_parts = [seg]
                else:
                    buffer_parts = candidate_parts

        _flush(apply_overlap=False)
        return chunks
