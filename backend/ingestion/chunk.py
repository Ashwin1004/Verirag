"""Token-based recursive cross-page text chunking with exact character-offset page mapping."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass

import tiktoken

from backend.ingestion.parse import ParsedPage

_SPLIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\n\n+"),
    re.compile(r"\n"),
    re.compile(r"(?<=[.?!])\s+"),
    re.compile(r"\s+"),
)


@dataclass(slots=True)
class Chunk:
    """A token-bounded text chunk with stable ID and provenance metadata."""

    chunk_id: str
    doc_id: str
    file_name: str
    title: str
    page_number: int
    page_start: int
    page_end: int
    chunk_index: int
    token_count: int
    text: str
    chapter: str = ""
    page_label: str = ""
    junk_ratio: float = 0.0
    math_heavy: bool = False
    low_quality: bool = False


def compute_junk_ratio(text: str) -> float:
    """Return share of non-alphabetic characters among non-whitespace chars in `text`."""
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return 0.0
    alpha_count = sum(1 for ch in non_ws if ch.isalpha())
    return round((len(non_ws) - alpha_count) / len(non_ws), 4)


def is_math_heavy(text: str, threshold: float = 0.22) -> bool:
    """Return True if non-alphabetic symbols make up at least `threshold` of non-whitespace chars."""
    non_ws_len = sum(1 for ch in text if not ch.isspace())
    if non_ws_len < 20:
        return False
    return compute_junk_ratio(text) >= threshold


def _get_encoding(encoding_name: str) -> tiktoken.Encoding:
    """Return a tiktoken Encoding instance for `encoding_name`."""
    return tiktoken.get_encoding(encoding_name)


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count tokens in `text` using tiktoken."""
    enc = _get_encoding(encoding_name)
    return len(enc.encode(text))


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Trim leading and trailing whitespace inside `text[start:end]`."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return start, end


def _split_span_recursive(
    text: str,
    start: int,
    end: int,
    max_span_tokens: int,
    hard_max_tokens: int,
    enc: tiktoken.Encoding,
    level: int = 0,
) -> list[tuple[int, int]]:
    """Recursively split `text[start:end]` into exact `(s, e)` character spans.

    Tries to split spans exceeding `max_span_tokens` along natural boundaries
    (paragraphs, lines, sentences, words) so overlap aligns cleanly, while strictly
    guaranteeing every returned span has `<= hard_max_tokens` tokens.
    """
    trimmed = _trim_span(text, start, end)
    if trimmed is None:
        return []
    start, end = trimmed
    tok_len = len(enc.encode(text[start:end]))
    if tok_len <= max_span_tokens:
        return [(start, end)]

    for lvl in range(level, len(_SPLIT_PATTERNS)):
        pattern = _SPLIT_PATTERNS[lvl]
        pieces: list[tuple[int, int]] = []
        cursor = start
        for match in pattern.finditer(text, start, end):
            seg = _trim_span(text, cursor, match.start())
            if seg is not None:
                pieces.append(seg)
            cursor = match.end()
        tail = _trim_span(text, cursor, end)
        if tail is not None:
            pieces.append(tail)

        if len(pieces) <= 1:
            continue

        result: list[tuple[int, int]] = []
        for p_start, p_end in pieces:
            p_toks = len(enc.encode(text[p_start:p_end]))
            if p_toks <= max_span_tokens:
                result.append((p_start, p_end))
            else:
                result.extend(
                    _split_span_recursive(
                        text,
                        p_start,
                        p_end,
                        max_span_tokens=max_span_tokens,
                        hard_max_tokens=hard_max_tokens,
                        enc=enc,
                        level=lvl + 1,
                    )
                )
        if result:
            return result

    if tok_len <= hard_max_tokens:
        return [(start, end)]

    # Hard token-slice fallback for unspaced blocks exceeding hard_max_tokens.
    tokens = enc.encode(text[start:end])
    char_slices: list[tuple[int, int]] = []
    pos = start
    for t_idx in range(0, len(tokens), hard_max_tokens):
        piece_str = enc.decode(tokens[t_idx : t_idx + hard_max_tokens])
        if not piece_str:
            continue
        found = text.find(piece_str, pos, end)
        if found != -1:
            p_trimmed = _trim_span(text, found, found + len(piece_str))
            if p_trimmed is not None:
                char_slices.append(p_trimmed)
            pos = found + len(piece_str)
        else:
            # Approximate proportional slice if replacement chars occur in decode.
            approx_len = max(1, int(len(text[pos:end]) * (len(piece_str) / max(1, len(text[start:end])))))
            p_end = min(end, pos + approx_len)
            p_trimmed = _trim_span(text, pos, p_end)
            if p_trimmed is not None:
                char_slices.append(p_trimmed)
            pos = p_end
    return char_slices


def _pack_char_spans(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    enc: tiktoken.Encoding,
) -> list[tuple[int, int]]:
    """Pack `text` into `(char_start, char_end)` chunks strictly `<= chunk_size` tokens."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")

    trimmed = _trim_span(text, 0, len(text))
    if trimmed is None:
        return []
    if len(enc.encode(text[trimmed[0] : trimmed[1]])) <= chunk_size:
        return [trimmed]

    # Split down to sentence-scale units (~max(32, chunk_overlap // 2) tokens) so
    # adjacent chunks overlap cleanly on sentence/line boundaries without offset drift.
    leaf_target = max(32, chunk_overlap // 2) if chunk_overlap > 0 else chunk_size
    leaf_target = min(leaf_target, chunk_size)
    spans = _split_span_recursive(
        text,
        trimmed[0],
        trimmed[1],
        max_span_tokens=leaf_target,
        hard_max_tokens=chunk_size,
        enc=enc,
    )

    chunks: list[tuple[int, int]] = []
    idx = 0

    while idx < len(spans):
        c_start = spans[idx][0]
        c_end = spans[idx][1]
        start_idx = idx
        idx += 1

        while idx < len(spans):
            cand_end = spans[idx][1]
            if len(enc.encode(text[c_start:cand_end])) <= chunk_size:
                c_end = cand_end
                idx += 1
            else:
                break

        chunks.append((c_start, c_end))
        if idx >= len(spans):
            break

        if chunk_overlap > 0:
            # Step backward from `idx` while keeping suffix within `chunk_overlap` tokens,
            # guaranteeing start_idx advances by at least 1 span.
            back_idx = idx
            while back_idx > start_idx + 1:
                cand_start = spans[back_idx - 1][0]
                if len(enc.encode(text[cand_start:c_end])) > chunk_overlap:
                    break
                back_idx -= 1

            if back_idx < idx:
                idx = back_idx
            else:
                # Single span exceeded chunk_overlap; re-slice exact trailing character offset
                # inside `text` so the next chunk overlaps without mutating strings.
                prev_toks = enc.encode(text[c_start:c_end])
                next_toks = len(enc.encode(text[spans[idx][0] : spans[idx][1]]))
                avail = chunk_size - next_toks - 1
                carry = min(chunk_overlap, avail) if avail > 0 else 0
                if carry > 0:
                    tail_str = enc.decode(prev_toks[-carry:]).strip()
                    if tail_str:
                        pos = text.rfind(tail_str, c_start + 1, c_end)
                        if pos != -1 and len(enc.encode(text[pos : spans[idx][1]])) <= chunk_size:
                            spans[idx] = (pos, spans[idx][1])

    return chunks


def split_text_tokens(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    encoding_name: str = "cl100k_base",
) -> list[str]:
    """Split `text` into chunks up to `chunk_size` tokens with `chunk_overlap` tokens."""
    enc = _get_encoding(encoding_name)
    return [text[s:e] for s, e in _pack_char_spans(text, chunk_size, chunk_overlap, enc)]


def make_chunk_id(
    doc_id: str,
    chapter: str,
    page_start: int,
    page_end: int,
    chunk_index: int,
    text: str,
) -> str:
    """Return a deterministic SHA-256 chunk identifier."""
    payload = f"{doc_id}:{chapter}:{page_start}-{page_end}:{chunk_index}:{text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _pages_for_char_span(
    c_start: int,
    c_end: int,
    page_spans: list[tuple[int, int, int, str]],
) -> tuple[int, int, str]:
    """Return (page_start, page_end, first_page_label) overlapping `[c_start, c_end)`."""
    overlapping = [
        (pn, lbl)
        for p_start, p_end, pn, lbl in page_spans
        if p_end > c_start and p_start < c_end
    ]
    if not overlapping:
        # Fallback if chunk fell strictly inside separator (should never happen after trim).
        for p_start, p_end, pn, lbl in page_spans:
            if c_start <= p_end:
                return pn, pn, lbl
        last = page_spans[-1]
        return last[2], last[2], last[3]
    p_start_num = overlapping[0][0]
    p_end_num = overlapping[-1][0]
    first_label = next((lbl for _, lbl in overlapping if lbl), "")
    return p_start_num, p_end_num, first_label


def chunk_pages(
    pages: list[ParsedPage],
    chunk_size: int,
    chunk_overlap: int,
    encoding_name: str = "cl100k_base",
    math_heavy_ratio: float = 0.22,
    low_quality_ratio: float = 0.35,
) -> list[Chunk]:
    """Chunk continuous cleaned chapter text and map each chunk's char span to page_start/page_end."""
    enc = _get_encoding(encoding_name)
    grouped: dict[tuple[str, str], list[ParsedPage]] = defaultdict(list)
    group_order: list[tuple[str, str]] = []

    for page in pages:
        key = (page.doc_id, page.chapter)
        if key not in grouped:
            group_order.append(key)
        grouped[key].append(page)

    chunks: list[Chunk] = []
    for key in group_order:
        group_pages = grouped[key]
        first_page = group_pages[0]

        # Build the final continuous chapter string and record exact per-page char spans.
        chapter_parts: list[str] = []
        page_spans: list[tuple[int, int, int, str]] = []
        cursor = 0
        for idx, page in enumerate(group_pages):
            if idx > 0:
                cursor += 2  # "\n\n" separator between cleaned pages
            p_text = page.text
            p_start = cursor
            p_end = p_start + len(p_text)
            page_spans.append((p_start, p_end, page.page_number, page.page_label))
            chapter_parts.append(p_text)
            cursor = p_end

        chapter_text = "\n\n".join(chapter_parts)
        char_chunks = _pack_char_spans(
            chapter_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            enc=enc,
        )

        for chunk_idx, (c_start, c_end) in enumerate(char_chunks):
            chunk_text = chapter_text[c_start:c_end]
            page_start, page_end, page_label = _pages_for_char_span(
                c_start, c_end, page_spans
            )
            token_count = len(enc.encode(chunk_text))
            junk_ratio = compute_junk_ratio(chunk_text)
            non_ws_len = sum(1 for c in chunk_text if not c.isspace())
            math_heavy = non_ws_len >= 20 and junk_ratio >= math_heavy_ratio
            low_quality = non_ws_len >= 20 and junk_ratio >= low_quality_ratio
            chunk_id = make_chunk_id(
                doc_id=first_page.doc_id,
                chapter=first_page.chapter,
                page_start=page_start,
                page_end=page_end,
                chunk_index=chunk_idx,
                text=chunk_text,
            )
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=first_page.doc_id,
                    file_name=first_page.file_name,
                    title=first_page.title,
                    page_number=page_start,
                    page_start=page_start,
                    page_end=page_end,
                    chunk_index=chunk_idx,
                    token_count=token_count,
                    text=chunk_text,
                    chapter=first_page.chapter,
                    page_label=page_label,
                    junk_ratio=junk_ratio,
                    math_heavy=math_heavy,
                    low_quality=low_quality,
                )
            )

    return chunks
