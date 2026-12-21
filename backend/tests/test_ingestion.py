"""Unit tests for Phase 1/1b ingestion cleaning, cross-page chunking, and quality flags."""

from __future__ import annotations

import random

import tiktoken

from backend.ingestion.chunk import (
    chunk_pages,
    compute_junk_ratio,
    count_tokens,
    is_math_heavy,
    split_text_tokens,
)
from backend.ingestion.clean import CleanStats, clean_document_pages, clean_page_text, is_junk_line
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
            chapter="1 Intro",
        ),
        ParsedPage(
            doc_id="doc_alpha",
            file_name="alpha.pdf",
            title="Alpha Report",
            page_number=2,
            text=_make_sample_text(50),
            chapter="1 Intro",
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
        shared_str = ""
        max_chars = min(len(prev_chunk), len(next_chunk))
        for k in range(max_chars, 0, -1):
            if prev_chunk.endswith(next_chunk[:k]):
                shared_str = next_chunk[:k]
                break
        shared_tokens = len(enc.encode(shared_str)) if shared_str else 0
        assert shared_tokens > 0, "Expected non-zero overlap between adjacent chunks"
        assert shared_tokens <= 32


def test_cross_page_chunking_tracks_page_range_and_respects_chapters() -> None:
    """Chunks span consecutive pages inside one chapter and never cross chapter boundaries."""
    pages = [
        ParsedPage("d1", "book.pdf", "Book", 10, _make_sample_text(25), chapter="1 Entropy"),
        ParsedPage("d1", "book.pdf", "Book", 11, _make_sample_text(25), chapter="1 Entropy"),
        ParsedPage("d1", "book.pdf", "Book", 12, _make_sample_text(15), chapter="2 Codes"),
        ParsedPage("d2", "other.pdf", "Other", 1, _make_sample_text(15), chapter="1 Other"),
    ]
    chunks = chunk_pages(pages, chunk_size=600, chunk_overlap=100)

    ch1_chunks = [c for c in chunks if c.doc_id == "d1" and c.chapter == "1 Entropy"]
    ch2_chunks = [c for c in chunks if c.doc_id == "d1" and c.chapter == "2 Codes"]
    d2_chunks = [c for c in chunks if c.doc_id == "d2"]

    assert len(ch1_chunks) == 1
    assert ch1_chunks[0].page_start == 10
    assert ch1_chunks[0].page_end == 11
    assert ch1_chunks[0].page_number == 10

    assert len(ch2_chunks) == 1
    assert ch2_chunks[0].page_start == 12
    assert ch2_chunks[0].page_end == 12

    assert len(d2_chunks) == 1
    assert "Sentence number" in d2_chunks[0].text


def test_cleaner_fixes_hyphenation_noise_and_repeating_headers() -> None:
    """Cleaner removes repeating headers/footers, standalone page numbers, and hyphen breaks."""
    raw_pages = [
        ParsedPage(
            "d1",
            "doc.pdf",
            "Doc",
            i,
            f"ACME QUARTERLY REPORT\n\nSome hy-\nphenated text on page {i}.\n\n{i}\nConfidential Footer",
        )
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


def test_cleaner_odd_even_headers_and_junk_line_filter() -> None:
    """Odd/even headers and symbol junk lines drop while equation numbers and formulas stay."""
    raw_pages = [
        ParsedPage("d1", "book.pdf", "Book", 1, "Source Coding ° 1\n! $ ! ! 2 ! 3\nI(xi) = -log P(xi)\n(1.1)", chapter="1 Source Coding"),
        ParsedPage("d1", "book.pdf", "Book", 2, "2 ° Book Title\n8]\\Œ 'Œ8 % !\nEntropy is uncertainty.", chapter="1 Source Coding"),
        ParsedPage("d1", "book.pdf", "Book", 3, "Source Coding ° 3\nBody text odd page 3.", chapter="1 Source Coding"),
        ParsedPage("d1", "book.pdf", "Book", 4, "4 ° Book Title\nBody text even page 4.", chapter="1 Source Coding"),
    ]
    stats = CleanStats()
    cleaned = clean_document_pages(raw_pages, remove_references=False, stats_out=stats)
    assert stats.dropped_junk_lines == 2
    assert "I(xi) = -log P(xi)" in cleaned[0].text
    assert "(1.1)" in cleaned[0].text
    assert "! $ ! ! 2 ! 3" not in cleaned[0].text
    assert "8]\\Œ 'Œ8 % !" not in cleaned[1].text
    assert is_junk_line("! $ ! ! 2 ! 3")
    assert not is_junk_line("(1.1)")
    assert not is_junk_line("I(xi) = -log P(xi)")


def test_quality_flags_and_junk_ratio() -> None:
    """junk_ratio, math_heavy, and low_quality classify prose, equations, and garbled text."""
    prose = "Information entropy measures the average uncertainty of a discrete random variable."
    eq_text = "H(X) = - sum_{i=1}^n p(x_i) log_2 p(x_i) + 1/2 * (0.25 + 0.75) = 1.000"
    garbled = "a 12345 67890 !@# $%^ &*() 98765 43210 <>?/ ;:'[] {}=+-_"

    assert compute_junk_ratio(prose) < 0.22
    assert not is_math_heavy(prose)
    assert is_math_heavy(eq_text)

    pages = [ParsedPage("d1", "book.pdf", "Book", 1, garbled, chapter="1 Intro")]
    chunks = chunk_pages(pages, chunk_size=600, chunk_overlap=100, math_heavy_ratio=0.22, low_quality_ratio=0.35)
    assert len(chunks) == 1
    assert chunks[0].junk_ratio >= 0.35
    assert chunks[0].math_heavy is True
    assert chunks[0].low_quality is True


def test_twenty_random_chunks_match_page_start_and_page_end() -> None:
    """For 20 random chunks, start/end snippets map accurately to page_start and page_end."""
    pages = [
        ParsedPage(
            doc_id="book",
            file_name="book.pdf",
            title="Test Book",
            page_number=p,
            text=" ".join(
                f"Page {p} sentence {s} covers information theory, entropy, and error control coding."
                for s in range(1, 25)
            ),
            chapter=f"Chapter {(p - 1) // 15 + 1}",
        )
        for p in range(1, 31)
    ]
    chunks = chunk_pages(pages, chunk_size=600, chunk_overlap=100)
    assert len(chunks) >= 20

    page_map = {p.page_number: p.text for p in pages}
    rng = random.Random(123)
    for c in rng.sample(chunks, 20):
        assert c.page_start <= c.page_end
        assert c.page_number == c.page_start
        joined_span = "\n\n".join(page_map[p] for p in range(c.page_start, c.page_end + 1))
        first_80 = c.text[:80]
        last_80 = c.text[-80:]
        assert first_80 in joined_span
        assert last_80 in joined_span
        # Confirm chunk actually starts on page_start and ends on page_end
        # (either all 80 chars are on that page, or the edge fragment crosses the page break).
        assert first_80 in page_map[c.page_start] or c.text[:15] in page_map[c.page_start]
        assert last_80 in page_map[c.page_end] or c.text[-15:] in page_map[c.page_end]
        # Confirm page_start and page_end are tight (neither end page is superfluous).
        if c.page_end > c.page_start:
            without_first = "\n\n".join(page_map[p] for p in range(c.page_start + 1, c.page_end + 1))
            without_last = "\n\n".join(page_map[p] for p in range(c.page_start, c.page_end))
            assert c.text not in without_first
            assert c.text not in without_last
