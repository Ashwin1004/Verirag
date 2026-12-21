"""Unit tests for Phase 1 ingestion cleaning and chunking."""

from __future__ import annotations

import tiktoken

from backend.ingestion.chunk import chunk_pages, count_tokens, is_math_heavy, split_text_tokens
from backend.ingestion.clean import clean_document_pages, clean_page_text
from backend.ingestion.parse import ParsedPage


def _make_sample_text(num_sentences: int = 80) -> str:
    """Create multi-sentence deterministic sample prose for chunker tests."""
    return " ".join(
        f"Sentence number {i} describes retrieval augmented generation and verification pipelines."
        for i in range(1, num_sentences + 1)
    )


def test_chunker_never_exceeds_size_limit() -> None:
    """Every chunk produced by split_text_tokens and chunk_pages must respect chunk_size."""
    text = _make_sample_text(120)
    chunk_size = 120
    overlap = 25

    chunks = split_text_tokens(text, chunk_size=chunk_size, chunk_overlap=overlap)
    assert len(chunks) > 1
    for c in chunks:
        assert count_tokens(c) <= chunk_size

    # Also test a single huge unspaced token block that forces token-slice fallback.
    giant_block = "word" * 500
    block_chunks = split_text_tokens(giant_block, chunk_size=64, chunk_overlap=16)
    assert len(block_chunks) > 1
    for c in block_chunks:
        assert count_tokens(c) <= 64


def test_chunk_ids_are_stable_across_runs() -> None:
    """Repeated chunk_pages runs on identical pages must yield identical chunk_ids."""
    pages = [
        ParsedPage(
            doc_id="doc_alpha",
            file_name="alpha.pdf",
            title="Alpha Report",
            page_number=1,
            text=_make_sample_text(60),
        ),
        ParsedPage(
            doc_id="doc_alpha",
            file_name="alpha.pdf",
            title="Alpha Report",
            page_number=2,
            text=_make_sample_text(50),
        ),
    ]

    run1 = chunk_pages(pages, chunk_size=150, chunk_overlap=30)
    run2 = chunk_pages(pages, chunk_size=150, chunk_overlap=30)

    assert [c.chunk_id for c in run1] == [c.chunk_id for c in run2]
    assert len({c.chunk_id for c in run1}) == len(run1)


def test_chunker_overlap_works() -> None:
    """Adjacent chunks from long text must share trailing/leading text when overlap > 0."""
    enc = tiktoken.get_encoding("cl100k_base")
    text = _make_sample_text(70)
    chunks = split_text_tokens(text, chunk_size=120, chunk_overlap=30)
    assert len(chunks) >= 2

    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        # Find longest suffix of prev_chunk that matches a prefix of next_chunk.
        shared_str = ""
        max_chars = min(len(prev_chunk), len(next_chunk))
        for k in range(max_chars, 0, -1):
            if prev_chunk.endswith(next_chunk[:k]):
                shared_str = next_chunk[:k]
                break
        shared_tokens = len(enc.encode(shared_str)) if shared_str else 0
        assert shared_tokens > 0, "Expected non-zero overlap between adjacent chunks"
        assert shared_tokens <= 32


def test_chunks_do_not_cross_document_boundaries() -> None:
    """Chunks from distinct documents must keep separate doc_ids and file_names."""
    pages = [
        ParsedPage(doc_id="d1", file_name="one.pdf", title="One", page_number=1, text="Alpha beta gamma."),
        ParsedPage(doc_id="d2", file_name="two.pdf", title="Two", page_number=1, text="Delta epsilon zeta."),
    ]
    chunks = chunk_pages(pages, chunk_size=600, chunk_overlap=100)
    assert len(chunks) == 2
    assert chunks[0].doc_id == "d1" and "Delta" not in chunks[0].text
    assert chunks[1].doc_id == "d2" and "Alpha" not in chunks[1].text


def test_cleaner_fixes_hyphenation_noise_and_repeating_headers() -> None:
    """Cleaner removes repeating headers/footers, standalone page numbers, and hyphen breaks."""
    raw_pages = [
        ParsedPage("d1", "doc.pdf", "Doc", i, f"ACME QUARTERLY REPORT\n\nSome hy-\nphenated text on page {i}.\n\n{i}\nConfidential Footer")
        for i in range(1, 5)
    ]
    cleaned = clean_document_pages(raw_pages, remove_references=False)
    assert len(cleaned) == 4
    for p in cleaned:
        assert "ACME QUARTERLY REPORT" not in p.text
        assert "Confidential Footer" not in p.text
        assert "hyphenated" in p.text
        assert not any(line.strip().isdigit() for line in p.text.splitlines())


def test_cleaner_preserves_references_by_default() -> None:
    """References section stays intact unless remove_references=True."""
    text = "Main findings here.\n\nReferences\n[1] Vaswani et al. 2017."
    kept = clean_page_text(text, remove_references=False)
    stripped = clean_page_text(text, remove_references=True)
    assert "Vaswani" in kept
    assert "Vaswani" not in stripped


def test_cleaner_odd_even_headers_and_math_heavy_flag() -> None:
    """Odd and even pages strip distinct repeating headers, and math-heavy text is flagged."""
    raw_pages = [
        ParsedPage("d1", "book.pdf", "Book", 1, "Source Coding ° 1\nBody text odd page 1.", chapter="1 Source Coding"),
        ParsedPage("d1", "book.pdf", "Book", 2, "2 ° Book Title\nBody text even page 2.", chapter="1 Source Coding"),
        ParsedPage("d1", "book.pdf", "Book", 3, "Source Coding ° 3\nBody text odd page 3.", chapter="1 Source Coding"),
        ParsedPage("d1", "book.pdf", "Book", 4, "4 ° Book Title\nBody text even page 4.", chapter="1 Source Coding"),
        ParsedPage("d1", "book.pdf", "Book", 5, "Source Coding ° 5\nBody text odd page 5.", chapter="1 Source Coding"),
        ParsedPage("d1", "book.pdf", "Book", 6, "6 ° Book Title\nBody text even page 6.", chapter="1 Source Coding"),
    ]
    cleaned = clean_document_pages(raw_pages, remove_references=False)
    for p in cleaned:
        assert "Book Title" not in p.text
        assert "Source Coding °" not in p.text

    prose = "Information entropy measures the average uncertainty of a discrete random variable."
    garbled_math = "H(X) = - sum_{i=1}^n p(x_i) log_2 p(x_i) + 1/2 * (0.25 + 0.75) = 1.000"
    assert not is_math_heavy(prose)
    assert is_math_heavy(garbled_math)
