"""PDF page-by-page text and metadata extraction using PyMuPDF."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

_FRONT_MATTER_KEYWORDS = (
    "title",
    "contents",
    "table of contents",
    "preface",
    "foreword",
    "dedication",
    "acknowledg",
    "list of figures",
    "list of tables",
    "list of abbreviations",
    "abbreviations",
    "about the author",
    "copyright",
)
_BACK_MATTER_KEYWORDS = (
    "index",
    "alphabetical index",
    "subject index",
    "author index",
    "glossary",
)
_CHAPTER_HEADING_RE = re.compile(r"^\s*(?:chapter\s+\d+|\d+\s+[A-Z]).{2,80}$", re.IGNORECASE)


@dataclass(slots=True)
class ParsedPage:
    """Extracted text and provenance metadata for a single PDF page."""

    doc_id: str
    file_name: str
    title: str
    page_number: int
    text: str
    chapter: str = ""
    page_label: str = ""


@dataclass(slots=True)
class ParseStats:
    """Summary counters collected during directory parsing."""

    documents: int
    total_pages: int
    extractable_pages: int
    kept_pages: int
    skipped_empty_pages: int
    empty_ratio: float
    dropped_ranges: list[str] = field(default_factory=list)


def make_doc_id(file_name: str) -> str:
    """Return a deterministic short SHA-256 identifier for a document file name."""
    return hashlib.sha256(file_name.encode("utf-8")).hexdigest()[:16]


def _pick_title(metadata_title: str | None, first_page_text: str, file_name: str) -> str:
    """Choose a clean document title from PDF metadata, first heading, or file name."""
    if metadata_title:
        candidate = " ".join(metadata_title.strip().split())
        stem = Path(file_name).stem
        if (
            candidate
            and not candidate.lower().endswith(".pdf")
            and candidate.lower() not in {"untitled", "document", stem.lower()}
        ):
            return candidate[:200]

    lines = [" ".join(ln.strip().split()) for ln in first_page_text.splitlines() if ln.strip()]
    if lines:
        # Combine short leading cover title lines before an edition/author line.
        title_parts: list[str] = []
        for line in lines[:4]:
            if any(tok in line.lower() for tok in ("edition", "by ", "university", "press", "chapter")):
                break
            if len(line) <= 80 and not line.isdigit():
                title_parts.append(line)
        if title_parts:
            return " ".join(title_parts)[:200]

    return file_name


def _is_front_matter_title(title: str) -> bool:
    """Return True if a TOC title represents book front matter."""
    norm = " ".join(title.lower().strip().split())
    return any(norm == kw or norm.startswith(kw + " ") for kw in _FRONT_MATTER_KEYWORDS)


def _is_back_matter_title(title: str) -> bool:
    """Return True if a TOC title represents trailing back matter (e.g. Index)."""
    norm = " ".join(title.lower().strip().split())
    return any(norm == kw or norm.startswith(kw + " ") for kw in _BACK_MATTER_KEYWORDS)


def _detect_content_bounds_and_chapters(
    doc: pymupdf.Document,
    skip_front_back_matter: bool,
) -> tuple[int, int, dict[int, str], list[str]]:
    """Determine (start_page, end_page, page_to_chapter, dropped_descriptions) from TOC."""
    total_pages = len(doc)
    start_page = 1
    end_page = total_pages
    dropped: list[str] = []
    page_to_chapter: dict[int, str] = {}

    toc = doc.get_toc() or []
    if toc:
        if skip_front_back_matter:
            for _lvl, title, page_num in toc:
                if page_num >= 1 and not _is_front_matter_title(title):
                    start_page = page_num
                    break

            for _lvl, title, page_num in reversed(toc):
                if page_num > start_page and _is_back_matter_title(title):
                    end_page = min(end_page, page_num - 1)
                elif page_num <= end_page:
                    break

            if start_page > 1:
                dropped.append(f"1-{start_page - 1} (front matter: title, contents, preface, abbreviations)")
            if end_page < total_pages:
                dropped.append(f"{end_page + 1}-{total_pages} (back matter: alphabetical index)")

        # Build page -> chapter mapping from TOC entries within content range.
        chapter_entries: list[tuple[int, str]] = []
        for lvl, title, page_num in toc:
            if page_num < start_page or page_num > end_page:
                continue
            clean_title = " ".join(title.strip().split())
            if lvl == 1 and clean_title.upper().startswith("PART"):
                continue
            chapter_entries.append((page_num, clean_title))

        chapter_entries.sort(key=lambda item: item[0])
        for idx, (ch_start, ch_title) in enumerate(chapter_entries):
            ch_end = (
                chapter_entries[idx + 1][0] - 1
                if idx + 1 < len(chapter_entries)
                else end_page
            )
            for p in range(ch_start, ch_end + 1):
                page_to_chapter[p] = ch_title

    return start_page, end_page, page_to_chapter, dropped


def parse_pdf(
    pdf_path: Path,
    skip_front_back_matter: bool = True,
    max_empty_ratio: float = 0.10,
) -> tuple[list[ParsedPage], int, int, int, list[str]]:
    """Extract non-empty content pages from a single PDF file.

    Verifies that empty pages do not exceed `max_empty_ratio` before returning.
    Returns (parsed_pages, total_pages, extractable_pages, skipped_empty_pages, dropped_ranges).
    """
    file_name = pdf_path.name
    doc_id = make_doc_id(file_name)
    pages: list[ParsedPage] = []

    with pymupdf.open(pdf_path) as doc:
        total_pages = len(doc)
        if total_pages == 0:
            return [], 0, 0, 0, []

        raw_page_texts: list[str] = [(page.get_text("text") or "").strip() for page in doc]
        empty_pages = sum(1 for txt in raw_page_texts if not txt)
        extractable_pages = total_pages - empty_pages
        empty_ratio = empty_pages / total_pages

        if empty_ratio > max_empty_ratio:
            raise ValueError(
                f"PDF '{file_name}' appears scanned/non-text: "
                f"{empty_pages}/{total_pages} pages ({empty_ratio:.1%}) have no extractable text "
                f"(limit {max_empty_ratio:.0%}). Stopping without indexing."
            )

        first_non_empty = next((txt for txt in raw_page_texts if txt), "")
        metadata_title = (doc.metadata or {}).get("title")
        title = _pick_title(metadata_title, first_non_empty, file_name)

        start_page, end_page, page_to_chapter, dropped_ranges = _detect_content_bounds_and_chapters(
            doc, skip_front_back_matter=skip_front_back_matter
        )

        current_chapter = ""
        for idx in range(start_page, end_page + 1):
            text = raw_page_texts[idx - 1]
            if not text:
                continue

            chapter = page_to_chapter.get(idx, "")
            if not chapter:
                first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
                if _CHAPTER_HEADING_RE.match(first_line):
                    current_chapter = " ".join(first_line.split())
                chapter = current_chapter

            page_label = (doc[idx - 1].get_label() or "").strip()
            pages.append(
                ParsedPage(
                    doc_id=doc_id,
                    file_name=file_name,
                    title=title,
                    page_number=idx,
                    text=text,
                    chapter=chapter,
                    page_label=page_label,
                )
            )

    return pages, total_pages, extractable_pages, empty_pages, dropped_ranges


def parse_directory(
    input_dir: Path,
    skip_front_back_matter: bool = True,
    max_empty_ratio: float = 0.10,
) -> tuple[list[ParsedPage], ParseStats]:
    """Parse all PDF files inside `input_dir` sorted by file name."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    pdf_files = sorted(input_dir.glob("*.pdf"), key=lambda p: p.name.lower())
    all_pages: list[ParsedPage] = []
    total_pages = 0
    extractable_pages = 0
    skipped_empty_pages = 0
    all_dropped: list[str] = []

    for pdf_path in pdf_files:
        doc_pages, doc_total, doc_extractable, doc_empty, dropped = parse_pdf(
            pdf_path,
            skip_front_back_matter=skip_front_back_matter,
            max_empty_ratio=max_empty_ratio,
        )
        all_pages.extend(doc_pages)
        total_pages += doc_total
        extractable_pages += doc_extractable
        skipped_empty_pages += doc_empty
        for rng in dropped:
            all_dropped.append(f"{pdf_path.name}: {rng}")

    empty_ratio = (skipped_empty_pages / total_pages) if total_pages else 0.0
    stats = ParseStats(
        documents=len(pdf_files),
        total_pages=total_pages,
        extractable_pages=extractable_pages,
        kept_pages=len(all_pages),
        skipped_empty_pages=skipped_empty_pages,
        empty_ratio=empty_ratio,
        dropped_ranges=all_dropped,
    )
    return all_pages, stats
