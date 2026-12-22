"""Unified retrieval entry point supporting vector, hybrid, and hybrid_rerank modes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from backend.app.baseline import retrieve_baseline_chunks
from backend.app.config import Settings, get_settings
from backend.app.retrieval.bm25 import default_bm25_paths
from backend.app.retrieval.hybrid import hybrid_search
from backend.app.retrieval.rerank import rerank_chunks

RetrievalMode = Literal["vector", "hybrid", "hybrid_rerank"]


def resolve_namespace_and_bm25(
    *,
    namespace: str | None = None,
    bm25_path: Path | None = None,
    settings: Settings | None = None,
) -> tuple[str, Path, Path]:
    """Resolve active `(namespace, chunks_path, bm25_path)` honoring `KNOWLEDGE_BASE`."""
    cfg = settings or get_settings()
    default_chunks, default_bm25 = default_bm25_paths(cfg)
    if namespace:
        ns = namespace
    elif cfg.KNOWLEDGE_BASE == "open":
        ns = cfg.OPEN_PINECONE_NAMESPACE
    else:
        ns = cfg.PINECONE_NAMESPACE
    return ns, default_chunks, bm25_path or default_bm25


def retrieve(
    query: str,
    mode: RetrievalMode | None = None,
    *,
    top_k_retrieve: int | None = None,
    top_k_rerank: int | None = None,
    namespace: str | None = None,
    bm25_path: Path | None = None,
    chunks_path: Path | None = None,
    use_cache: bool = True,
    settings: Settings | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Retrieve top `TOP_K_RERANK` chunks using `"vector"`, `"hybrid"`, or `"hybrid_rerank"`.

    Returns `(chunks, info_dict)` where `info_dict` records `mode`,
    `candidates_considered`, `reranked`, and `cache_hit`.
    """
    cfg = settings or get_settings()
    resolved_mode: RetrievalMode = mode or cfg.RETRIEVAL_MODE
    k_ret = top_k_retrieve or cfg.TOP_K_RETRIEVE
    k_final = top_k_rerank or cfg.TOP_K_RERANK

    ns, def_chunks, def_bm25 = resolve_namespace_and_bm25(
        namespace=namespace,
        bm25_path=bm25_path,
        settings=cfg,
    )
    c_path = chunks_path or def_chunks

    if resolved_mode == "vector":
        chunks = retrieve_baseline_chunks(
            query,
            top_k=k_final,
            namespace=ns,
            settings=cfg,
        )
        return chunks, {
            "mode": "vector",
            "candidates_considered": len(chunks),
            "reranked": False,
            "cache_hit": False,
            "namespace": ns,
        }

    if resolved_mode in ("hybrid", "hybrid_rerank"):
        fused, stats = hybrid_search(
            query,
            top_k_retrieve=k_ret,
            namespace=ns,
            bm25_path=def_bm25,
            chunks_path=c_path,
            settings=cfg,
        )
        if resolved_mode == "hybrid":
            return fused[:k_final], {
                "mode": "hybrid",
                "candidates_considered": len(fused),
                "reranked": False,
                "cache_hit": False,
                "namespace": ns,
                **stats,
            }

        reranked, rr_info = rerank_chunks(
            query,
            fused,
            top_n=k_final,
            use_cache=use_cache,
            settings=cfg,
        )
        return reranked, {
            "mode": "hybrid_rerank",
            "candidates_considered": len(fused),
            "reranked": bool(rr_info.get("reranked", False)),
            "cache_hit": bool(rr_info.get("cache_hit", False)),
            "namespace": ns,
            **stats,
        }

    raise ValueError(f"Unsupported retrieval mode '{resolved_mode}'.")
