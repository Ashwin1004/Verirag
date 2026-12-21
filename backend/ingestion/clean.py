"""Text cleaning utilities for extracted PDF pages (odd/even header/footer aware)."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from backend.ingestion.parse import ParsedPage

_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
_PAGE_NUMBER_LINE_RE = re.compile(
    r"^\s*(?:[-–—]\s*)?(?:page\s+)?\d+(?:\s*(?:/|of)\s*\d+)?(?:\s*[-–—])?\s*$",
    re.IGNORECASE,
)
_REFERENCES_HEADER_RE = re.compile(
    r"(?im)^\s*(?:references|bibliography|works\s+cited)\s*$"
)
_MULTI_SPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def _normalize_edge_line(line: str) -> str:
    """Normalize digits and whitespace when comparing candidate headers/footers."""
    normalized = _MULTI_SPACE_RE.sub(" ", line.strip())
    return re.sub(r"\d+", "#", normalized)


def _detect_repeating_edge_lines(
    pages: list[ParsedPage], min_ratio: float = 0.6
) -> tuple[set[str], set[str]]:
    """Identify header (first-line) and footer (last-line) patterns repeating across pages."""
    if len(pages) < 2:
        return set(), set()

    first_counts: Counter[str] = Counter()
    last_counts: Counter[str] = Counter()

    for page in pages:
        lines = [ln.strip() for ln in page.text.splitlines() if ln.strip()]
        if not lines:
            continue
        first_norm = _normalize_edge_line(lines[0])
        last_norm = _normalize_edge_line(lines[-1])
        if len(first_norm) <= 120:
            first_counts[first_norm] += 1
        if len(last_norm) <= 120:
            last_counts[last_norm] += 1

    threshold = max(2, int(len(pages) * min_ratio))
    repeating_headers = {k for k, v in first_counts.items() if v >= threshold}
    repeating_footers = {k for k, v in last_counts.items() if v >= threshold}
    return repeating_headers, repeating_footers


def _strip_edge_lines(text: str, headers: set[str], footers: set[str]) -> str:
    """Remove detected repeating header/footer lines and standalone page numbers."""
    lines = text.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    if lines and headers and _normalize_edge_line(lines[0]) in headers:
        lines.pop(0)
    if lines and footers and _normalize_edge_line(lines[-1]) in footers:
        lines.pop()

    cleaned_lines: list[str] = []
    for line in lines:
        if _PAGE_NUMBER_LINE_RE.match(line):
            continue
        cleaned_lines.append(_MULTI_SPACE_RE.sub(" ", line).strip())

    return "\n".join(cleaned_lines)


def clean_page_text(
    text: str,
    headers: set[str] | None = None,
    footers: set[str] | None = None,
    remove_references: bool = False,
) -> str:
    """Clean a single page's extracted text while preserving paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _strip_edge_lines(text, headers or set(), footers or set())
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    if remove_references:
        match = _REFERENCES_HEADER_RE.search(text)
        if match:
            text = text[: match.start()]
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def clean_document_pages(
    pages: list[ParsedPage], remove_references: bool = False
) -> list[ParsedPage]:
    """Clean extracted pages per document with separate odd/even header & footer detection."""
    grouped: dict[str, list[ParsedPage]] = defaultdict(list)
    doc_order: list[str] = []
    for page in pages:
        if page.doc_id not in grouped:
            doc_order.append(page.doc_id)
        grouped[page.doc_id].append(page)

    cleaned_pages: list[ParsedPage] = []
    for doc_id in doc_order:
        doc_pages = grouped[doc_id]

        # Detect book-wide repeating headers/footers separately for odd and even pages.
        doc_headers_by_parity: dict[int, set[str]] = {}
        doc_footers_by_parity: dict[int, set[str]] = {}
        for parity in (0, 1):
            parity_pages = [p for p in doc_pages if p.page_number % 2 == parity]
            h, f = _detect_repeating_edge_lines(parity_pages)
            doc_headers_by_parity[parity] = h
            doc_footers_by_parity[parity] = f

        # Also detect chapter-specific odd/even running headers/footers.
        chapter_groups: dict[tuple[str, int], list[ParsedPage]] = defaultdict(list)
        for p in doc_pages:
            if p.chapter:
                chapter_groups[(p.chapter, p.page_number % 2)].append(p)

        chapter_edges: dict[tuple[str, int], tuple[set[str], set[str]]] = {}
        for key, group in chapter_groups.items():
            chapter_edges[key] = _detect_repeating_edge_lines(group)

        for page in doc_pages:
            parity = page.page_number % 2
            headers = set(doc_headers_by_parity.get(parity, set()))
            footers = set(doc_footers_by_parity.get(parity, set()))
            if page.chapter and (page.chapter, parity) in chapter_edges:
                ch_h, ch_f = chapter_edges[(page.chapter, parity)]
                headers.update(ch_h)
                footers.update(ch_f)

            cleaned_text = clean_page_text(
                page.text,
                headers=headers,
                footers=footers,
                remove_references=remove_references,
            )
            if not cleaned_text:
                continue
            cleaned_pages.append(
                ParsedPage(
                    doc_id=page.doc_id,
                    file_name=page.file_name,
                    title=page.title,
                    page_number=page.page_number,
                    text=cleaned_text,
                    chapter=page.chapter,
                    page_label=page.page_label,
                )
            )

    return cleaned_pages
