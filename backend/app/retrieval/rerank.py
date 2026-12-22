"""Hosted reranker with disk cache, COHERE_RPM rate limit, persisted call counter, and fallback."""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Any

import cohere
import diskcache

from backend.app.config import Settings, get_settings
from backend.app.llm import RateLimiter
from backend.app.stub import is_stub_mode

logger = logging.getLogger(__name__)

_CACHE_LOCK = threading.Lock()
_RERANK_CACHES: dict[Path, diskcache.Cache] = {}
_COHERE_LIMITERS: dict[tuple[int, Path], RateLimiter] = {}
_COHERE_CALLS_KEY = "cohere:rerank:calls"


def _get_rerank_cache(cache_dir: Path) -> diskcache.Cache:
    """Return disk cache for Cohere rerank responses."""
    target = cache_dir / "rerank"
    with _CACHE_LOCK:
        if target not in _RERANK_CACHES:
            target.mkdir(parents=True, exist_ok=True)
            _RERANK_CACHES[target] = diskcache.Cache(str(target))
        return _RERANK_CACHES[target]


def _get_cohere_limiter(rpm: int, cache_dir: Path) -> RateLimiter:
    """Return per-minute RateLimiter for Cohere rerank."""
    rl_dir = cache_dir / "ratelimit"
    key = (rpm, rl_dir)
    with _CACHE_LOCK:
        if key not in _COHERE_LIMITERS:
            rl_dir.mkdir(parents=True, exist_ok=True)
            _COHERE_LIMITERS[key] = RateLimiter(
                rpm_limit=rpm,
                tpm_limit=0,
                rpd_limit=0,
                output_tpm_limit=0,
                state_cache=diskcache.Cache(str(rl_dir)),
            )
        return _COHERE_LIMITERS[key]


def _record_cohere_call(cache_dir: Path) -> None:
    """Increment persisted Cohere monthly and total API call counters."""
    rl_dir = cache_dir / "ratelimit"
    rl_dir.mkdir(parents=True, exist_ok=True)
    rl_cache = diskcache.Cache(str(rl_dir))
    month_key = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m")
    with _CACHE_LOCK:
        data = dict(rl_cache.get(_COHERE_CALLS_KEY, {}) or {})
        by_month = dict(data.get("by_month", {}) or {})
        by_month[month_key] = int(by_month.get(month_key, 0)) + 1
        data["by_month"] = by_month
        data["total"] = int(data.get("total", 0)) + 1
        rl_cache[_COHERE_CALLS_KEY] = data


def get_cohere_call_counts(settings: Settings | None = None) -> dict[str, Any]:
    """Return persisted Cohere rerank call counts (`month_calls`, `total_calls`, `month`)."""
    cfg = settings or get_settings()
    rl_dir = cfg.CACHE_DIR / "ratelimit"
    month_key = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m")
    if not rl_dir.exists():
        return {"month": month_key, "month_calls": 0, "total_calls": 0}
    rl_cache = diskcache.Cache(str(rl_dir))
    data = dict(rl_cache.get(_COHERE_CALLS_KEY, {}) or {})
    by_month = dict(data.get("by_month", {}) or {})
    return {
        "month": month_key,
        "month_calls": int(by_month.get(month_key, 0)),
        "total_calls": int(data.get("total", 0)),
    }


def build_rerank_cache_key(
    model: str,
    query: str,
    chunk_ids: list[str],
    top_n: int,
) -> str:
    """Build deterministic cache key keyed by `(model, query, sorted chunk_ids, top_n)`."""
    payload = json.dumps(
        {
            "model": model,
            "query": query,
            "chunk_ids": sorted(chunk_ids),
            "top_n": top_n,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def rerank_chunks(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    top_n: int | None = None,
    use_cache: bool = True,
    settings: Settings | None = None,
    cache: diskcache.Cache | None = None,
    client: Any | None = None,
    limiter: RateLimiter | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rerank `candidates` via Cohere Rerank with cache, COHERE_RPM limiter, and fallback."""
    cfg = settings or get_settings()
    k = top_n or cfg.TOP_K_RERANK
    if not candidates:
        return [], {"reranked": False, "cache_hit": False, "provider": cfg.RERANKER_PROVIDER}
    if is_stub_mode(cfg) and client is None:
        return [dict(c) for c in candidates[:k]], {
            "reranked": False,
            "cache_hit": False,
            "provider": "stub",
        }

    model = cfg.COHERE_RERANK_MODEL
    chunk_ids = [str(c.get("chunk_id") or "") for c in candidates]
    cache_store = cache if cache is not None else _get_rerank_cache(cfg.CACHE_DIR)
    key = build_rerank_cache_key(model, query, chunk_ids, k)

    if use_cache and key in cache_store:
        cached = cache_store[key]
        by_id = {str(c.get("chunk_id") or ""): c for c in candidates}
        ordered: list[dict[str, Any]] = []
        for cid, rel_score in cached["ranked"]:
            if cid in by_id:
                item = dict(by_id[cid])
                item["rerank_score"] = round(float(rel_score), 6)
                item["score"] = round(float(rel_score), 6)
                ordered.append(item)
        if ordered:
            return ordered[:k], {"reranked": True, "cache_hit": True, "provider": "cohere"}

    try:
        if not cfg.COHERE_API_KEY.strip() and client is None:
            raise RuntimeError("COHERE_API_KEY is missing in .env")

        co_client = client or cohere.ClientV2(api_key=cfg.COHERE_API_KEY)
        co_limiter = limiter or _get_cohere_limiter(cfg.COHERE_RPM, cfg.CACHE_DIR)
        co_limiter.acquire("cohere:rerank", estimated_tokens=0)

        docs = [str(c.get("text") or "") for c in candidates]
        resp = co_client.rerank(
            model=model,
            query=query,
            documents=docs,
            top_n=min(k, len(candidates)),
        )
        if client is None or cache is None:
            _record_cohere_call(cfg.CACHE_DIR)

        reranked: list[dict[str, Any]] = []
        ranked_pairs: list[tuple[str, float]] = []
        for item_res in getattr(resp, "results", []) or []:
            idx = int(item_res.index)
            if 0 <= idx < len(candidates):
                rel = float(item_res.relevance_score)
                c_copy = dict(candidates[idx])
                c_copy["rerank_score"] = round(rel, 6)
                c_copy["score"] = round(rel, 6)
                reranked.append(c_copy)
                ranked_pairs.append((str(c_copy.get("chunk_id") or ""), rel))

        if not reranked:
            raise RuntimeError("Cohere rerank returned empty results.")

        if use_cache:
            cache_store[key] = {"ranked": ranked_pairs}

        return reranked[:k], {"reranked": True, "cache_hit": False, "provider": "cohere"}
    except Exception as exc:
        logger.warning(
            "Cohere rerank failed (%s: %s); falling back to un-reranked RRF order.",
            type(exc).__name__,
            exc,
        )
        return [dict(c) for c in candidates[:k]], {
            "reranked": False,
            "cache_hit": False,
            "provider": "fallback",
            "error": str(exc)[:120],
        }
