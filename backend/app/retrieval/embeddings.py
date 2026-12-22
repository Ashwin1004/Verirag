"""Embedding helpers using fastembed BGE models."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

from backend.app.config import get_settings


@lru_cache(maxsize=4)
def _get_embedder(model_name: str) -> TextEmbedding:
    """Return a cached fastembed TextEmbedding instance for `model_name`."""
    return TextEmbedding(model_name=model_name)


@lru_cache(maxsize=512)
def _embed_query_cached(query: str, model_name: str) -> tuple[float, ...]:
    """Compute and LRU-cache L2-normalized query embedding tuple."""
    embedder = _get_embedder(model_name)
    vectors = list(embedder.query_embed(query))
    return tuple(_l2_normalize(vectors[0]))


def clear_query_embedding_cache() -> None:
    """Clear the in-memory query embedding LRU cache (useful for tests)."""
    _embed_query_cached.cache_clear()


def get_embedding_dimension(model_name: str | None = None) -> int:
    """Return the vector dimension for the configured embedding model."""
    name = model_name or get_settings().EMBEDDING_MODEL
    return int(TextEmbedding.get_embedding_size(name))


def _l2_normalize(vector: np.ndarray) -> list[float]:
    """Return an L2-normalized float list for a 1-D embedding vector."""
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.tolist()


def embed_documents(
    texts: list[str],
    model_name: str | None = None,
    batch_size: int | None = None,
) -> list[list[float]]:
    """Embed document chunks with fastembed's passage embedder (normalized)."""
    if not texts:
        return []
    settings = get_settings()
    name = model_name or settings.EMBEDDING_MODEL
    bs = batch_size or settings.EMBEDDING_BATCH_SIZE
    embedder = _get_embedder(name)
    vectors = list(embedder.passage_embed(texts, batch_size=bs))
    return [_l2_normalize(v) for v in vectors]


def embed_query(query: str, model_name: str | None = None) -> list[float]:
    """Embed a search query with fastembed's query embedder (LRU-cached)."""
    settings = get_settings()
    name = model_name or settings.EMBEDDING_MODEL
    return list(_embed_query_cached(query, name))
