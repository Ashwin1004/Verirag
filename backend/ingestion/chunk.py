"""Token-based recursive text chunking with tiktoken."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import tiktoken

from backend.ingestion.parse import ParsedPage


@dataclass(slots=True)
class Chunk:
    """A token-bounded text chunk with stable ID and provenance metadata."""

    chunk_id: str
    doc_id: str
    file_name: str
    title: str
    page_number: int
    chunk_index: int
    token_count: int
    text: str
    chapter: str = ""
    page_label: str = ""
    math_heavy: bool = False


def is_math_heavy(text: str, threshold: float = 0.22) -> bool:
    """Return True if non-alphabetic symbols make up at least `threshold` of non-whitespace chars."""
    non_ws = [ch for ch in text if not ch.isspace()]
    if len(non_ws) < 20:
        return False
    alpha_count = sum(1 for ch in non_ws if ch.isalpha())
    non_alpha_ratio = (len(non_ws) - alpha_count) / len(non_ws)
    return non_alpha_ratio >= threshold


def _get_encoding(encoding_name: str) -> tiktoken.Encoding:
    """Return a tiktoken Encoding instance for `encoding_name`."""
    return tiktoken.get_encoding(encoding_name)


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count tokens in `text` using tiktoken."""
    enc = _get_encoding(encoding_name)
    return len(enc.encode(text))


def _recursive_split_segments(
    text: str,
    chunk_size: int,
    enc: tiktoken.Encoding,
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", "? ", "! ", " "),
) -> list[str]:
    """Recursively split `text` into segments each having <= `chunk_size` tokens."""
    stripped = text.strip()
    if not stripped:
        return []
    tokens = enc.encode(stripped)
    if len(tokens) <= chunk_size:
        return [stripped]

    for sep in separators:
        if sep not in stripped:
            continue
        parts = stripped.split(sep)
        # Re-attach sentence/word boundary separator to preserve readable spacing.
        reconstructed: list[str] = []
        for idx, part in enumerate(parts):
            piece = part if idx == len(parts) - 1 else (part + sep if sep in {". ", "? ", "! "} else part)
            piece = piece.strip()
            if piece:
                reconstructed.append(piece)

        if len(reconstructed) <= 1:
            continue

        result: list[str] = []
        for piece in reconstructed:
            if len(enc.encode(piece)) <= chunk_size:
                result.append(piece)
            else:
                next_seps = separators[separators.index(sep) + 1 :]
                result.extend(_recursive_split_segments(piece, chunk_size, enc, next_seps))
        if result:
            return result

    # Hard token-window fallback when a single token sequence exceeds chunk_size.
    slices: list[str] = []
    for start in range(0, len(tokens), chunk_size):
        piece = enc.decode(tokens[start : start + chunk_size]).strip()
        if piece:
            slices.append(piece)
    return slices


def split_text_tokens(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    encoding_name: str = "cl100k_base",
) -> list[str]:
    """Split `text` into chunks up to `chunk_size` tokens with `chunk_overlap` tokens."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")

    enc = _get_encoding(encoding_name)
    stripped = text.strip()
    if not stripped:
        return []

    if len(enc.encode(stripped)) <= chunk_size:
        return [stripped]

    segments = _recursive_split_segments(stripped, chunk_size, enc)
    chunks: list[str] = []
    idx = 0

    while idx < len(segments):
        current_segs: list[str] = []
        start_idx = idx

        while idx < len(segments):
            candidate = " ".join(current_segs + [segments[idx]]).strip()
            if len(enc.encode(candidate)) <= chunk_size:
                current_segs.append(segments[idx])
                idx += 1
            else:
                break

        if not current_segs:
            # Should not occur because _recursive_split_segments caps each segment <= chunk_size.
            current_segs = [segments[idx]]
            idx += 1

        chunk_text = " ".join(current_segs).strip()
        chunks.append(chunk_text)

        if idx >= len(segments):
            break

        if chunk_overlap > 0:
            # Walk backward to keep trailing segments within chunk_overlap tokens,
            # while guaranteeing start_idx advances by at least 1 segment.
            overlap_tokens = 0
            back_idx = idx
            while back_idx > start_idx + 1:
                seg_tokens = len(enc.encode(segments[back_idx - 1]))
                if overlap_tokens + seg_tokens > chunk_overlap:
                    break
                overlap_tokens += seg_tokens
                back_idx -= 1

            if back_idx < idx:
                idx = back_idx
            else:
                # Single segment exceeded overlap; carry trailing tokens into next segment
                # while keeping total segment size strictly <= chunk_size.
                prev_toks = enc.encode(chunk_text)
                next_toks = len(enc.encode(segments[idx]))
                avail = chunk_size - next_toks - 1
                if avail > 0:
                    carry = min(chunk_overlap, avail)
                    tail_text = enc.decode(prev_toks[-carry:]).strip()
                    if tail_text:
                        merged = f"{tail_text} {segments[idx]}".strip()
                        if len(enc.encode(merged)) <= chunk_size:
                            segments[idx] = merged

    return chunks


def make_chunk_id(doc_id: str, page_number: int, chunk_index: int, text: str) -> str:
    """Return a deterministic SHA-256 chunk identifier."""
    payload = f"{doc_id}:{page_number}:{chunk_index}:{text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def chunk_pages(
    pages: list[ParsedPage],
    chunk_size: int,
    chunk_overlap: int,
    encoding_name: str = "cl100k_base",
    math_heavy_ratio: float = 0.22,
) -> list[Chunk]:
    """Chunk cleaned pages into token-bounded Chunks without crossing document boundaries."""
    chunks: list[Chunk] = []
    enc = _get_encoding(encoding_name)

    for page in pages:
        page_chunks = split_text_tokens(
            page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            encoding_name=encoding_name,
        )
        for chunk_idx, chunk_text in enumerate(page_chunks):
            token_count = len(enc.encode(chunk_text))
            chunk_id = make_chunk_id(
                doc_id=page.doc_id,
                page_number=page.page_number,
                chunk_index=chunk_idx,
                text=chunk_text,
            )
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=page.doc_id,
                    file_name=page.file_name,
                    title=page.title,
                    page_number=page.page_number,
                    chunk_index=chunk_idx,
                    token_count=token_count,
                    text=chunk_text,
                    chapter=page.chapter,
                    page_label=page.page_label,
                    math_heavy=is_math_heavy(chunk_text, threshold=math_heavy_ratio),
                )
            )

    return chunks
