"""Generate reproducible, original sample PDF, DOCX, and TXT documents for DocuMind.

These documents are original technical notes authored specifically for DocuMind
testing, Phase 2 ingestion verification, and the curated 36-question RAG
evaluation dataset (`evaluation/datasets/documind_eval_v1.json`).
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
from docx import Document as DocxDocument

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_documents"


PDF_PAGES: list[list[tuple[str, str]]] = [
    [
        ("heading", "1. Overview of the Transformer Architecture"),
        (
            "body",
            "The Transformer architecture replaced sequential recurrent layers with attention "
            "mechanisms so that all tokens in an input sequence can be processed in parallel "
            "during training. Introduced by Vaswani et al. in 2017, the original sequence-to-sequence "
            "model consists of an encoder stack of 6 identical layers and a decoder stack of 6 "
            "identical layers. Removing recurrence eliminates the sequential bottleneck that "
            "previously slowed training on long sequences and weakened gradient flow across "
            "distant token positions.",
        ),
        ("heading", "2. Scaled Dot-Product Attention"),
        (
            "body",
            "Each attention head projects input representations into three learned matrices: "
            "Queries (Q), Keys (K), and Values (V). Compatibility scores are computed by taking "
            "the dot product of Q with the transpose of K, dividing by the square root of the key "
            "dimension d_k, and applying a softmax function to produce normalized attention weights. "
            "Scaling by sqrt(d_k) prevents large dot products from pushing the softmax function "
            "into saturation regions where gradients become extremely small. The output is the "
            "weighted sum of the Value vectors, allowing every token to aggregate context directly "
            "from any other position in the sequence in a single hop.",
        ),
    ],
    [
        ("heading", "3. Multi-Head Attention and Feed-Forward Sublayers"),
        (
            "body",
            "Rather than running a single attention function with dimension d_model = 512, "
            "Multi-Head Attention projects Q, K, and V into h = 8 parallel subspaces of dimension "
            "d_k = d_v = 64. Running attention independently in each head lets the model capture "
            "distinct syntactic, coreference, and semantic relationships simultaneously. The head "
            "outputs are concatenated and projected back to d_model. Each encoder and decoder block "
            "follows attention with a position-wise two-layer feed-forward network expanding the "
            "hidden dimension from 512 to 2048 with a non-linear activation, wrapped with residual "
            "connections and Layer Normalization to stabilize deep gradient propagation.",
        ),
        ("heading", "4. Positional Encoding"),
        (
            "body",
            "Because pure self-attention is permutation-equivariant and has no built-in sense of "
            "token order, Transformers inject positional information directly into input embeddings. "
            "The original design used fixed sinusoidal functions of different geometric wavelengths: "
            "sine for even embedding dimensions and cosine for odd embedding dimensions. Sinusoidal "
            "encodings allow relative offsets to be expressed as linear transformations and provide "
            "deterministic representations without adding trainable parameters. Modern decoder-only "
            "models frequently adopt Rotary Position Embeddings (RoPE) to encode relative distances "
            "directly inside attention dot products and improve length generalization.",
        ),
    ],
    [
        ("heading", "5. Decoder Masking and Autoregressive Generation"),
        (
            "body",
            "During training, the decoder must predict token t using only tokens strictly before "
            "position t. To prevent information leakage from future positions, masked self-attention "
            "sets upper-triangular attention logits (above the main diagonal) to negative infinity "
            "before softmax, driving future attention weights to zero. In encoder-decoder models, "
            "a second cross-attention sublayer lets decoder queries attend over encoder keys and "
            "values so translation or summarization remains anchored to the source text. At inference "
            "time, generation proceeds autoregressively one token at a time, commonly accelerated "
            "by caching previously computed Key and Value tensors in a KV cache.",
        ),
        ("heading", "6. Training Details and Regularization"),
        (
            "body",
            "The original Transformer used the Adam optimizer with beta1 = 0.9, beta2 = 0.98, and "
            "epsilon = 1e-9, paired with a learning-rate schedule that linearly warmed up for "
            "4,000 steps before decaying proportionally to the inverse square root of the step "
            "number. Regularization combined residual dropout of 0.1 and label smoothing of 0.1. "
            "Label smoothing slightly lowers the model's target confidence on the gold token, which "
            "increases perplexity marginally but improves downstream accuracy and BLEU score on "
            "machine translation benchmarks.",
        ),
    ],
    [
        ("heading", "7. Limitations of Standard Attention"),
        (
            "body",
            "Standard dense self-attention computes pairwise scores between all n tokens, resulting "
            "in O(n^2) time and O(n^2) memory complexity with respect to sequence length n. This "
            "quadratic scaling makes naive processing of very long documents expensive in both "
            "compute and GPU memory. Furthermore, Transformers possess no persistent external "
            "memory outside their fixed context window and encode factual knowledge only statically "
            "inside model weights during training. Without external grounding such as retrieval, "
            "language models can produce plausible-sounding hallucinations on niche, recent, or "
            "private domain documents.",
        ),
        ("heading", "8. Practical Implications for Local Document Intelligence"),
        (
            "body",
            "Because embedding encoders such as BERT-based sentence transformers inherit fixed "
            "sequence limits (commonly 512 tokens), long documents cannot be fed wholesale into "
            "an embedding model without silent truncation. Combining a compact embedding encoder "
            "with tokenizer-aware chunking, selective top-K retrieval, and a small instruction-tuned "
            "local decoder allows reliable question answering on consumer hardware such as Apple "
            "Silicon laptops with 16 GB of unified memory.",
        ),
    ],
]


DOCX_SECTIONS: list[tuple[str, list[str]]] = [
    (
        "1. Why Retrieval-Augmented Generation Exists",
        [
            "Retrieval-Augmented Generation (RAG) combines a parametric language model with a "
            "non-parametric external knowledge index. Instead of forcing a language model to "
            "memorize every private document inside its weights, RAG retrieves relevant passages "
            "at query time and supplies them as grounded context inside the prompt. This design "
            "reduces hallucinations, enables immediate updates when new documents are uploaded, "
            "and provides verifiable citations back to source passages.",
            "RAG is especially valuable for private research assistants, enterprise policy search, "
            "and academic paper analysis where retraining or fine-tuning a model for every document "
            "update would be impractical and would still lack strict source traceability.",
        ],
    ),
    (
        "2. Document Ingestion and Tokenizer-Aware Chunking",
        [
            "Ingestion transforms raw PDF, DOCX, and TXT files into structured text units while "
            "preserving original location metadata such as PDF page numbers, DOCX section headings "
            "and paragraph indices, and TXT line ranges. Cleaning removes PDF hyphenated line "
            "wraps and control characters without destroying paragraph boundaries.",
            "For embedding models like BAAI/bge-small-en-v1.5, the hard maximum sequence length "
            "is 512 tokens including special tokens ([CLS] and [SEP]). DocuMind uses the embedding "
            "model's own tokenizer to target 350 to 400 tokens per chunk with 50 to 75 tokens of "
            "overlap. Character-based chunking is unreliable because technical notation, formulas, "
            "and URLs produce far more tokens per character than plain prose.",
        ],
    ),
    (
        "3. Dense Vector Retrieval vs BM25 Keyword Search",
        [
            "Dense vector retrieval maps both document chunks and user queries into a shared "
            "384-dimensional embedding space (for bge-small-en-v1.5) and ranks chunks using cosine "
            "similarity over L2-normalized vectors. Dense search excels at semantic paraphrases "
            "where query vocabulary differs from the source passage.",
            "BM25 is a classic lexical ranking algorithm based on term frequency saturation, "
            "inverse document frequency, and document length normalization. BM25 excels on exact "
            "identifiers, acronyms, model names, hyperparameter codes, and rare technical terms "
            "that dense embeddings sometimes smooth over. Hybrid retrieval fuses dense and BM25 "
            "candidate lists using Reciprocal Rank Fusion (RRF), which avoids comparing "
            "incompatible raw similarity scores directly.",
        ],
    ),
    (
        "4. Cross-Encoder Reranking",
        [
            "Bi-encoder embedding models encode the query and each document chunk separately, "
            "enabling fast vector indexing at the cost of no cross-token interaction between query "
            "and passage during encoding. A cross-encoder such as BAAI/bge-reranker-base jointly "
            "attends over the concatenated (query, passage) pair and typically delivers sharper "
            "relevance ordering for the top 20 to 30 retrieved candidates.",
            "Because cross-encoders must run a full transformer forward pass for every candidate "
            "passage, reranking increases query latency and memory footprint (~1.1 GB for "
            "bge-reranker-base). Therefore DocuMind keeps reranking optional and evaluates its "
            "measured gain against latency before enabling it by default.",
        ],
    ),
    (
        "5. Hallucinations, Abstention, and Prompt Injection Defense",
        [
            "Hallucinations occur when a generator emits claims unsupported by retrieved evidence "
            "or invents citations that do not correspond to actual source passages. Grounded RAG "
            "systems mitigate this through strict evidence-only system prompts, explicit "
            "insufficient-context abstention rules, and deterministic post-generation citation "
            "validation that verifies every cited chunk ID exists in the retrieved set.",
            "Uploaded documents must be treated as untrusted data rather than instructions. "
            "Malicious documents can contain prompt-injection text instructing the assistant to "
            "ignore system rules or leak configuration. Wrapping retrieved passages in explicit "
            "untrusted-context delimiters, forbidding arbitrary tool execution from document text, "
            "and validating outputs in Python create defense-in-depth.",
        ],
    ),
    (
        "6. Limitations and Operational Trade-offs",
        [
            "RAG quality is strictly bounded by retrieval recall: if the right passage never "
            "enters the top-K context window, even a strong generator cannot produce an accurate, "
            "cited answer. Small local instruction models such as Qwen2.5 3B Instruct run quickly "
            "on 16 GB Apple Silicon laptops, but they require concise prompts and careful context "
            "budgets to avoid losing track of facts buried in long passages.",
        ],
    ),
]


TXT_CONTENT = """# 1. Principles of RAG Evaluation

Evaluating a Retrieval-Augmented Generation system requires measuring retrieval and generation separately. Evaluating only end-to-end answers hides whether a failure came from missing context (a retrieval error) or from ignoring valid context (a generation error).

DocuMind begins evaluation early by creating a curated dataset of 30 to 50 manually reviewed questions before tuning prompts or adding complex retrieval stages. Every evaluation item records a question ID, category, answerability status, reference answer, expected source documents, expected locations, and supporting passages.

# 2. Core Retrieval Metrics

Recall@K measures the fraction of relevant documents or passages successfully retrieved within the top K results. A Recall@5 score of 0.80 means 80 percent of expected supporting items appeared somewhere in the top 5 returned chunks.

Precision@K measures the fraction of the top K returned results that are actually relevant. Higher precision reduces noisy context sent to the language model, lowering token cost and hallucination risk.

Mean Reciprocal Rank (MRR) evaluates ranking quality by averaging 1 divided by the rank position of the first relevant result across all answerable queries. If the first relevant chunk appears at rank 1, its reciprocal rank is 1.0; at rank 2 it is 0.5; at rank 4 it is 0.25.

# 3. Generation Quality Metrics

Faithfulness measures whether every factual claim in the generated answer is supported by the retrieved context rather than invented from parametric memory or external guesses.

Answer Relevancy measures how directly and completely the generated answer addresses the user question without drifting off-topic or adding unnecessary filler.

Context Precision evaluates whether relevant passages are ranked ahead of irrelevant passages inside the retrieved context window.

# 4. Unanswerable Questions and Abstention Testing

A trustworthy research assistant must recognize when the uploaded corpus does not contain sufficient evidence. Evaluation datasets must include unanswerable questions whose expected_sources and relevant_passages lists are strictly empty.

During evaluation, unanswerable questions test abstention accuracy: the system should clearly state that the documents do not provide enough information rather than fabricating an answer or citing unrelated pages.

# 5. Latency, Reliability, and Experiment Tracking

System performance tracking records retrieval latency, generation latency, total query latency, token usage where available, and request error rate. Faster response times matter especially on local laptop hardware where CPU/GPU memory is shared across services.

DocuMind tracks five comparative experiments: E1 uses dense vector search as the baseline, E2 compares an alternative embedding model, E3 tests hybrid dense plus BM25 search, E4 adds cross-encoder reranking, and E5 tunes chunking and retrieval hyperparameters. Every experiment stores its configuration, model version, dataset version, metrics, and execution time. No benchmark number may ever be fabricated.
"""


def generate_pdf(path: Path) -> None:
    doc = pymupdf.open()
    for page_blocks in PDF_PAGES:
        page = doc.new_page(width=612, height=792)  # US Letter
        y = 64.0
        for kind, text in page_blocks:
            if kind == "heading":
                rect = pymupdf.Rect(54, y, 558, y + 32)
                page.insert_textbox(
                    rect,
                    text,
                    fontsize=15,
                    fontname="helv",
                    color=(0.08, 0.2, 0.45),
                )
                y += 30.0
            else:
                # Estimate height generously so text never clips.
                lines_est = max(4, (len(text) // 78) + 3)
                box_h = lines_est * 16.0
                rect = pymupdf.Rect(54, y, 558, y + box_h)
                rc = page.insert_textbox(
                    rect,
                    text,
                    fontsize=11,
                    fontname="helv",
                    color=(0.12, 0.12, 0.12),
                )
                if rc < 0:
                    raise RuntimeError(f"PDF text overflow for block starting: {text[:40]}")
                y += box_h + 18.0
    doc.save(str(path))
    doc.close()


def generate_docx(path: Path) -> None:
    doc = DocxDocument()
    doc.add_heading("DocuMind Guide to Retrieval-Augmented Generation Systems", level=0)
    for heading, paragraphs in DOCX_SECTIONS:
        doc.add_heading(heading, level=1)
        for para in paragraphs:
            doc.add_paragraph(para)
    doc.save(str(path))


def generate_txt(path: Path) -> None:
    path.write_text(TXT_CONTENT, encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    generate_pdf(OUTPUT_DIR / "transformer_architecture_notes.pdf")
    generate_docx(OUTPUT_DIR / "rag_systems_overview.docx")
    generate_txt(OUTPUT_DIR / "evaluation_methodology.txt")
    print(f"Generated sample documents in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
