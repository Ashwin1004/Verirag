"""Tavily web search wrapper with disk caching and monthly call counting."""

from __future__ import annotations

import datetime
import hashlib
import json
import threading
from pathlib import Path
from typing import Any

import diskcache
from tavily import TavilyClient

from backend.app.config import Settings, get_settings
from backend.app.stub import is_stub_mode, stub_web_chunks

_LOCK = threading.Lock()
_CACHES: dict[Path, diskcache.Cache] = {}
_TAVILY_CALLS_KEY = "tavily:search:calls"


def _get_tavily_cache(cache_dir: Path) -> diskcache.Cache:
    """Return shared diskcache instance for Tavily search responses."""
    target = cache_dir / "tavily"
    with _LOCK:
        if target not in _CACHES:
            target.mkdir(parents=True, exist_ok=True)
            _CACHES[target] = diskcache.Cache(str(target))
        return _CACHES[target]


def _record_tavily_call(cache_dir: Path) -> None:
    """Increment persisted Tavily monthly and total search counters."""
    rl_dir = cache_dir / "ratelimit"
    rl_dir.mkdir(parents=True, exist_ok=True)
    rl_cache = diskcache.Cache(str(rl_dir))
    month_key = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m")
    with _LOCK:
        data = dict(rl_cache.get(_TAVILY_CALLS_KEY, {}) or {})
        by_month = dict(data.get("by_month", {}) or {})
        by_month[month_key] = int(by_month.get(month_key, 0)) + 1
        data["by_month"] = by_month
        data["total"] = int(data.get("total", 0)) + 1
        rl_cache[_TAVILY_CALLS_KEY] = data


def get_tavily_call_counts(settings: Settings | None = None) -> dict[str, Any]:
    """Return persisted Tavily search counts (`month`, `month_calls`, `total_calls`)."""
    cfg = settings or get_settings()
    rl_dir = cfg.CACHE_DIR / "ratelimit"
    month_key = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m")
    if not rl_dir.exists():
        return {"month": month_key, "month_calls": 0, "total_calls": 0}
    rl_cache = diskcache.Cache(str(rl_dir))
    data = dict(rl_cache.get(_TAVILY_CALLS_KEY, {}) or {})
    by_month = dict(data.get("by_month", {}) or {})
    return {
        "month": month_key,
        "month_calls": int(by_month.get(month_key, 0)),
        "total_calls": int(data.get("total", 0)),
    }


def search_web(
    query: str,
    *,
    max_results: int = 5,
    use_cache: bool = True,
    settings: Settings | None = None,
    cache: diskcache.Cache | None = None,
    client: Any | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Run Tavily search (cached by query + max_results) and return `(web_chunks, cache_hit)`."""
    cfg = settings or get_settings()
    cache_store = cache if cache is not None else _get_tavily_cache(cfg.CACHE_DIR)
    key = hashlib.sha256(
        json.dumps({"query": query, "max_results": max_results}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    if use_cache and key in cache_store:
        return [dict(item) for item in cache_store[key]], True

    if is_stub_mode(cfg) and client is None:
        return stub_web_chunks(query, max_results=min(3, max_results)), False

    if not cfg.TAVILY_API_KEY.strip() and client is None:
        raise RuntimeError("TAVILY_API_KEY is missing in .env")

    tavily_client = client or TavilyClient(api_key=cfg.TAVILY_API_KEY)
    resp = tavily_client.search(query=query, max_results=max_results)
    if client is None or cache is None:
        _record_tavily_call(cfg.CACHE_DIR)

    chunks: list[dict[str, Any]] = []
    for idx, item in enumerate(resp.get("results", []) or [], start=1):
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or url or f"Web Source {idx}").strip()
        content = str(item.get("content") or item.get("snippet") or "").strip()
        if not content:
            continue
        chunks.append(
            {
                "chunk_id": f"web_{idx}_{hashlib.md5(url.encode('utf-8')).hexdigest()[:8]}",
                "source_type": "web",
                "url": url,
                "title": title,
                "text": content,
                "score": float(item.get("score", 0.0) or 0.0),
            }
        )

    if use_cache:
        cache_store[key] = chunks
    return [dict(c) for c in chunks], False
