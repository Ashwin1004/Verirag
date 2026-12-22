"""Hybrid retrieval combining vector search and BM25 via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.app.baseline import retrieve_baseline_chunks
from backend.app.config import Settings, get_settings
from backend.app.retrieval.bm25 import search_bm25


def rrf_merge(
    vector_chunks: list[dict[str, Any]],
    bm25_chunks: list[dict[str, Any]],
    *,
    k: int = 60,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Merge ranked `vector_chunks` and `bm25_chunks` lists via Reciprocal Rank Fusion (`k=60`)."""
    merged: dict[str, dict[str, Any]] = {}
    rrf_scores: dict[str, float] = {}

    for rank, chunk in enumerate(vector_chunks, start=1):
        cid = str(chunk.get("chunk_id") or "")
        if not cid:
            continue
        item = dict(chunk)
        item.setdefault("vector_score", float(chunk.get("score", 0.0) or 0.0))
        item.setdefault("bm25_score", 0.0)
        merged[cid] = item
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank))

    for rank, chunk in enumerate(bm25_chunks, start=1):
        cid = str(chunk.get("chunk_id") or "")
        if not cid:
            continue
        bm25_val = float(chunk.get("bm25_score", chunk.get("score", 0.0)) or 0.0)
        if cid in merged:
            merged[cid]["bm25_score"] = bm25_val
        else:
            item = dict(chunk)
            item["vector_score"] = 0.0
            item["bm25_score"] = bm25_val
            merged[cid] = item
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank))

    ordered = sorted(merged.values(), key=lambda c: rrf_scores[c["chunk_id"]], reverse=True)
    for item in ordered:
        rrf_val = round(rrf_scores[item["chunk_id"]], 6)
        item["rrf_score"] = rrf_val
        item["score"] = rrf_val

    return ordered[:top_k] if top_k is not None else ordered


def hybrid_search(
    query: str,
    *,
    top_k_retrieve: int | None = None,
    namespace: str | None = None,
    bm25_path: Path | None = None,
    chunks_path: Path | None = None,
    rrf_k: int = 60,
    settings: Settings | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Run vector search and BM25 in parallel-style sequence and merge via RRF (`k=60`)."""
    cfg = settings or get_settings()
    k_ret = top_k_retrieve or cfg.TOP_K_RETRIEVE
    vec_chunks = retrieve_baseline_chunks(
        query,
        top_k=k_ret,
        namespace=namespace,
        settings=cfg,
    )
    bm25_chunks = search_bm25(
        query,
        top_k=k_ret,
        bm25_path=bm25_path,
        chunks_path=chunks_path,
        settings=cfg,
    )
    fused = rrf_merge(vec_chunks, bm25_chunks, k=rrf_k)
    stats = {
        "vector_candidates": len(vec_chunks),
        "bm25_candidates": len(bm25_chunks),
        "fused_candidates": len(fused),
    }
    return fused, stats
