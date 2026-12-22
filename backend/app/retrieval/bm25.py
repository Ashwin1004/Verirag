"""BM25 keyword index construction, disk persistence, lazy loading, and search."""

from __future__ import annotations

import json
import pickle
import re
import threading
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from backend.app.config import Settings, get_settings
from backend.app.stub import is_stub_mode, stub_pinecone_chunks

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.IGNORECASE)
_BM25_LOCK = threading.Lock()
_BM25_CACHE: dict[Path, tuple[float, BM25Okapi, list[dict[str, Any]]]] = {}


def tokenize_bm25(text: str) -> list[str]:
    """Tokenize text for BM25: lowercase, keep numbers/acronyms/hyphenated terms, drop punctuation."""
    if not text:
        return []
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        tokens.append(raw)
        if "-" in raw:
            for part in raw.split("-"):
                if part and part != raw:
                    tokens.append(part)
    return tokens


def default_bm25_paths(settings: Settings | None = None) -> tuple[Path, Path]:
    """Return `(chunks_jsonl_path, bm25_pkl_path)` for the active knowledge base."""
    cfg = settings or get_settings()
    if cfg.KNOWLEDGE_BASE == "open":
        base = cfg.DATA_DIR / "open"
    else:
        base = cfg.PROCESSED_DIR
    return base / "chunks.jsonl", base / "bm25.pkl"


def _normalize_chunk(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize chunk metadata dict to standard retrieval fields."""
    p_num = int(raw.get("page_number") or raw.get("page_start") or 0)
    p_start = int(raw.get("page_start") or p_num)
    p_end = int(raw.get("page_end") or p_start)
    return {
        "chunk_id": str(raw.get("chunk_id") or ""),
        "file_name": str(raw.get("file_name") or ""),
        "title": str(raw.get("title") or ""),
        "chapter": str(raw.get("chapter") or ""),
        "page_number": p_num,
        "page_start": p_start,
        "page_end": p_end,
        "text": str(raw.get("text") or ""),
        "math_heavy": bool(raw.get("math_heavy", False)),
        "low_quality": bool(raw.get("low_quality", False)),
        "junk_ratio": float(raw.get("junk_ratio", 0.0) or 0.0),
    }


def build_bm25_index(
    chunks_path: Path | None = None,
    bm25_path: Path | None = None,
    settings: Settings | None = None,
) -> tuple[BM25Okapi, list[dict[str, Any]]]:
    """Build a `BM25Okapi` index from `chunks.jsonl` and persist it to `bm25.pkl`."""
    default_chunks, default_pkl = default_bm25_paths(settings)
    c_path = chunks_path or default_chunks
    p_path = bm25_path or default_pkl

    if not c_path.exists():
        raise FileNotFoundError(f"Chunks JSONL not found for BM25 build: {c_path}")

    chunks: list[dict[str, Any]] = []
    for line in c_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            chunks.append(_normalize_chunk(json.loads(line)))
    if not chunks:
        raise ValueError(f"No chunks found in {c_path}")

    corpus = [tokenize_bm25(c["text"]) for c in chunks]
    bm25 = BM25Okapi(corpus)

    p_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = p_path.with_suffix(".pkl.tmp")
    with tmp_path.open("wb") as fh:
        pickle.dump({"bm25": bm25, "chunks": chunks}, fh)
    tmp_path.replace(p_path)

    with _BM25_LOCK:
        _BM25_CACHE[p_path] = (p_path.stat().st_mtime, bm25, chunks)
    return bm25, chunks


def load_bm25_index(
    bm25_path: Path | None = None,
    chunks_path: Path | None = None,
    settings: Settings | None = None,
) -> tuple[BM25Okapi, list[dict[str, Any]]]:
    """Lazily load `bm25.pkl` from disk (building it from `chunks.jsonl` if missing)."""
    default_chunks, default_pkl = default_bm25_paths(settings)
    p_path = bm25_path or default_pkl
    c_path = chunks_path or default_chunks

    if not p_path.exists():
        return build_bm25_index(chunks_path=c_path, bm25_path=p_path, settings=settings)

    mtime = p_path.stat().st_mtime
    with _BM25_LOCK:
        cached = _BM25_CACHE.get(p_path)
        if cached is not None and cached[0] == mtime:
            return cached[1], cached[2]

    with p_path.open("rb") as fh:
        payload = pickle.load(fh)
    bm25 = payload["bm25"]
    chunks = [_normalize_chunk(c) for c in payload["chunks"]]

    with _BM25_LOCK:
        _BM25_CACHE[p_path] = (mtime, bm25, chunks)
    return bm25, chunks


def search_bm25(
    query: str,
    top_k: int = 20,
    *,
    bm25_path: Path | None = None,
    chunks_path: Path | None = None,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Return top-`top_k` chunks scored by BM25 for `query`."""
    q_tokens = tokenize_bm25(query)
    if not q_tokens or top_k <= 0:
        return []

    try:
        bm25, chunks = load_bm25_index(
            bm25_path=bm25_path,
            chunks_path=chunks_path,
            settings=settings,
        )
    except FileNotFoundError:
        if is_stub_mode(settings):
            return stub_pinecone_chunks(query, top_k=min(5, top_k))
        raise
    scores = bm25.get_scores(q_tokens)
    ranked_indices = sorted(range(len(chunks)), key=lambda i: float(scores[i]), reverse=True)

    results: list[dict[str, Any]] = []
    for idx in ranked_indices[:top_k]:
        score = float(scores[idx])
        if score <= 0.0 and results:
            break
        item = dict(chunks[idx])
        item["bm25_score"] = round(score, 6)
        item["score"] = round(score, 6)
        results.append(item)
    return results
