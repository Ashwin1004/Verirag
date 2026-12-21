"""Text cleaning utilities for extracted PDF pages (odd/even headers and junk filtering)."""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from backend.ingestion.parse import ParsedPage

logger = logging.getLogger(__name__)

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
_EQUATION_NUM_RE = re.compile(r"^\(\d+(?:\.\d+)*\)$")
_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_MATH_HINT_RE = re.compile(
    r"[=<>≤≥±×÷]|\b(?:log|ln|exp|sin|cos|mod|GF|LCM|Pr|lim|sum|min|max)\b",
    re.IGNORECASE,
)
_GARBAGE_PUNCT_RE = re.compile(r"[!\"#$%&'*\\@^_`~|]")


@dataclass(slots=True)
class CleanStats:
    """Line-level cleaning statistics collected across all pages."""

    dropped_junk_lines: int = 0
    sample_dropped_lines: list[str] | None = None
    sample_kept_eq_lines: list[str] | None = None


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


def is_junk_line(line: str) -> bool:
    """Return True if `line` is font-garbled symbol noise rather than prose or equation."""
    s = line.strip()
    if not s:
        return False
    if _EQUATION_NUM_RE.match(s):
        return False

    non_ws = [c for c in s if not c.isspace()]
    if not non_ws:
        return False
    if len(non_ws) == 1 and not non_ws[0].isalnum():
        return True

    ascii_alpha = sum(c.isascii() and c.isalpha() for c in non_ws)
    sym = sum(not c.isalnum() for c in non_ws)
    words = _WORD_RE.findall(s)
    has_eq = ("=" in s and len(s) >= 3) or bool(_MATH_HINT_RE.search(s))

    if ascii_alpha == 0 and not has_eq:
        return True

    garbage_punct = len(_GARBAGE_PUNCT_RE.findall(s))
    if garbage_punct >= 3 and len(words) < 4:
        return True

    if len(s) <= 45 and (sym / len(non_ws)) >= 0.45 and not has_eq and len(words) < 2:
        return True

    if (
        len(non_ws) >= 4
        and (ascii_alpha / len(non_ws)) < 0.25
        and len(words) < 2
        and not ("=" in s and len(words) >= 1)
    ):
        return True

    if (sym / len(non_ws)) >= 0.45 and not any(len(w) >= 3 for w in words) and not has_eq:
        return True

    return False


def _is_equation_like(line: str) -> bool:
    """Return True if a kept line looks like an equation or equation number."""
    s = line.strip()
    return bool(_EQUATION_NUM_RE.match(s) or ("=" in s and len(s) >= 3))


def _strip_edge_lines(
    text: str,
    headers: set[str],
    footers: set[str],
    dropped_collector: list[str] | None = None,
    kept_eq_collector: list[str] | None = None,
) -> tuple[str, int]:
    """Remove repeating headers/footers, standalone page numbers, and junk symbol lines."""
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
    dropped_count = 0
    for line in lines:
        if _PAGE_NUMBER_LINE_RE.match(line):
            continue
        collapsed = _MULTI_SPACE_RE.sub(" ", line).strip()
        if is_junk_line(collapsed):
            dropped_count += 1
            if dropped_collector is not None and collapsed:
                dropped_collector.append(collapsed)
            continue
        if kept_eq_collector is not None and collapsed and _is_equation_like(collapsed):
            kept_eq_collector.append(collapsed)
        cleaned_lines.append(collapsed)

    return "\n".join(cleaned_lines), dropped_count


def clean_page_text(
    text: str,
    headers: set[str] | None = None,
    footers: set[str] | None = None,
    remove_references: bool = False,
) -> str:
    """Clean a single page's extracted text while preserving paragraph breaks."""
    cleaned, _ = _clean_page_text_with_stats(
        text,
        headers=headers,
        footers=footers,
        remove_references=remove_references,
    )
    return cleaned


def _clean_page_text_with_stats(
    text: str,
    headers: set[str] | None = None,
    footers: set[str] | None = None,
    remove_references: bool = False,
    dropped_collector: list[str] | None = None,
    kept_eq_collector: list[str] | None = None,
) -> tuple[str, int]:
    """Clean a single page and return (cleaned_text, dropped_junk_lines)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text, dropped = _strip_edge_lines(
        text,
        headers or set(),
        footers or set(),
        dropped_collector=dropped_collector,
        kept_eq_collector=kept_eq_collector,
    )
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    if remove_references:
        match = _REFERENCES_HEADER_RE.search(text)
        if match:
            text = text[: match.start()]
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip(), dropped


def clean_document_pages(
    pages: list[ParsedPage],
    remove_references: bool = False,
    stats_out: CleanStats | None = None,
) -> list[ParsedPage]:
    """Clean extracted pages per document with separate odd/even header & footer detection."""
    grouped: dict[str, list[ParsedPage]] = defaultdict(list)
    doc_order: list[str] = []
    for page in pages:
        if page.doc_id not in grouped:
            doc_order.append(page.doc_id)
        grouped[page.doc_id].append(page)

    cleaned_pages: list[ParsedPage] = []
    total_dropped = 0
    dropped_samples: list[str] = []
    kept_eq_samples: list[str] = []

    for doc_id in doc_order:
        doc_pages = grouped[doc_id]

        doc_headers_by_parity: dict[int, set[str]] = {}
        doc_footers_by_parity: dict[int, set[str]] = {}
        for parity in (0, 1):
            parity_pages = [p for p in doc_pages if p.page_number % 2 == parity]
            h, f = _detect_repeating_edge_lines(parity_pages)
            doc_headers_by_parity[parity] = h
            doc_footers_by_parity[parity] = f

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

            cleaned_text, page_dropped = _clean_page_text_with_stats(
                page.text,
                headers=headers,
                footers=footers,
                remove_references=remove_references,
                dropped_collector=dropped_samples if len(dropped_samples) < 25 else None,
                kept_eq_collector=kept_eq_samples if len(kept_eq_samples) < 25 else None,
            )
            total_dropped += page_dropped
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

    logger.info("Cleaner dropped %d junk lines across %d pages.", total_dropped, len(pages))
    if stats_out is not None:
        stats_out.dropped_junk_lines = total_dropped
        stats_out.sample_dropped_lines = dropped_samples
        stats_out.sample_kept_eq_lines = kept_eq_samples

    return cleaned_pages
