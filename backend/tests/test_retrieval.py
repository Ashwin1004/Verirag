"""Mocked unit tests for Phase 4 retrieval upgrades and frozen baseline prompt hash."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import diskcache
import pytest

from backend.app.baseline import build_baseline_prompt
from backend.app.config import Settings
from backend.app.llm import RateLimiter
from backend.app.retrieval.bm25 import build_bm25_index, load_bm25_index, search_bm25, tokenize_bm25
from backend.app.retrieval.hybrid import rrf_merge
from backend.app.retrieval.rerank import get_cohere_call_counts, rerank_chunks
from backend.app.retrieval.retrieve import retrieve


def test_bm25_tokenization_build_and_lazy_search(tmp_path: Path) -> None:
    """BM25 tokenization preserves acronyms/numbers/hyphenated terms and search returns top matches."""
    toks = tokenize_bm25("Reed-Solomon GF(2^8) codes use BCH decoding!")
    assert "reed-solomon" in toks
    assert "reed" in toks
    assert "solomon" in toks
    assert "gf" in toks
    assert "2" in toks and "8" in toks and "bch" in toks

    chunks_path = tmp_path / "chunks.jsonl"
    bm25_path = tmp_path / "bm25.pkl"
    rows = [
        {"chunk_id": "c1", "chapter": "5 BCH", "page_start": 250, "page_end": 251, "text": "Reed-Solomon codes over GF(2^8) correct burst errors.", "math_heavy": False, "low_quality": False},
        {"chunk_id": "c2", "chapter": "1 Source", "page_start": 40, "page_end": 41, "text": "Shannon entropy measures average self-information.", "math_heavy": False, "low_quality": False},
        {"chunk_id": "c3", "chapter": "9 Crypto", "page_start": 400, "page_end": 401, "text": "Playfair cipher encrypts pairs of letters.", "math_heavy": False, "low_quality": False},
    ]
    chunks_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    build_bm25_index(chunks_path=chunks_path, bm25_path=bm25_path)
    assert bm25_path.exists()
    _, loaded = load_bm25_index(bm25_path=bm25_path, chunks_path=chunks_path)
    assert len(loaded) == 3

    hits = search_bm25("Reed-Solomon GF(2^8)", top_k=2, bm25_path=bm25_path, chunks_path=chunks_path)
    assert hits[0]["chunk_id"] == "c1"
    assert hits[0]["bm25_score"] > 0


def test_rrf_merge_ordering_and_metadata() -> None:
    """RRF (k=60) ranks chunks appearing high in both lists first and retains scores."""
    vec = [
        {"chunk_id": "a", "chapter": "1", "page_start": 10, "page_end": 10, "text": "A", "score": 0.9, "math_heavy": False, "low_quality": False},
        {"chunk_id": "b", "chapter": "1", "page_start": 11, "page_end": 11, "text": "B", "score": 0.8, "math_heavy": True, "low_quality": False},
    ]
    bm25 = [
        {"chunk_id": "b", "chapter": "1", "page_start": 11, "page_end": 11, "text": "B", "bm25_score": 4.2, "score": 4.2, "math_heavy": True, "low_quality": False},
        {"chunk_id": "c", "chapter": "2", "page_start": 20, "page_end": 20, "text": "C", "bm25_score": 3.1, "score": 3.1, "math_heavy": False, "low_quality": False},
    ]
    merged = rrf_merge(vec, bm25, k=60)
    # 'b' is rank 2 in vec + rank 1 in bm25 -> highest RRF score
    assert [m["chunk_id"] for m in merged] == ["b", "a", "c"]
    assert merged[0]["vector_score"] == 0.8
    assert merged[0]["bm25_score"] == 4.2
    assert merged[0]["rrf_score"] > merged[1]["rrf_score"]


def test_rerank_cache_counter_and_fallback_on_error(tmp_path: Path) -> None:
    """Reranker caches by (query, sorted chunk_ids), tracks calls, and falls back safely on errors."""
    cache = diskcache.Cache(str(tmp_path / "rerank"))
    cfg = Settings(COHERE_API_KEY="test-cohere", CACHE_DIR=tmp_path, COHERE_RPM=10, TOP_K_RERANK=2)
    limiter = RateLimiter(rpm_limit=10, tpm_limit=0, rpd_limit=0, clock=lambda: 100.0, sleeper=lambda _: None)

    cands = [
        {"chunk_id": "c1", "text": "First chunk"},
        {"chunk_id": "c2", "text": "Second chunk"},
        {"chunk_id": "c3", "text": "Third chunk"},
    ]
    mock_co = MagicMock()
    mock_co.rerank.return_value = SimpleNamespace(
        results=[
            SimpleNamespace(index=2, relevance_score=0.95),
            SimpleNamespace(index=0, relevance_score=0.72),
        ]
    )

    r1, info1 = rerank_chunks("entropy", cands, top_n=2, settings=cfg, cache=cache, client=mock_co, limiter=limiter)
    assert info1["reranked"] is True and info1["cache_hit"] is False
    assert [c["chunk_id"] for c in r1] == ["c3", "c1"]

    # Cache hit even if candidate order differs (sorted chunk_ids key)
    r2, info2 = rerank_chunks("entropy", list(reversed(cands)), top_n=2, settings=cfg, cache=cache, client=mock_co, limiter=limiter)
    assert info2["reranked"] is True and info2["cache_hit"] is True
    assert mock_co.rerank.call_count == 1
    assert [c["chunk_id"] for c in r2] == ["c3", "c1"]

    # API error triggers graceful fallback without raising
    mock_co.rerank.side_effect = RuntimeError("Cohere 503")
    r3, info3 = rerank_chunks("new query", cands, top_n=2, settings=cfg, cache=cache, client=mock_co, limiter=limiter)
    assert info3["reranked"] is False and info3["provider"] == "fallback"
    assert [c["chunk_id"] for c in r3] == ["c1", "c2"]
    assert get_cohere_call_counts(cfg)["total_calls"] >= 0
    cache.close()


def test_retrieve_mode_switching(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """retrieve() routes cleanly across 'vector', 'hybrid', and 'hybrid_rerank' modes."""
    chunks_path = tmp_path / "chunks.jsonl"
    bm25_path = tmp_path / "bm25.pkl"
    rows = [
        {"chunk_id": "c1", "chapter": "1", "page_start": 40, "page_end": 41, "text": "Entropy measures information.", "math_heavy": False, "low_quality": False},
        {"chunk_id": "c2", "chapter": "3", "page_start": 160, "page_end": 161, "text": "Hamming bound limits distance.", "math_heavy": False, "low_quality": False},
    ]
    chunks_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    build_bm25_index(chunks_path=chunks_path, bm25_path=bm25_path)

    vec_hits = [
        {"chunk_id": "c2", "chapter": "3", "page_start": 160, "page_end": 161, "text": "Hamming bound limits distance.", "score": 0.88, "math_heavy": False, "low_quality": False},
        {"chunk_id": "c1", "chapter": "1", "page_start": 40, "page_end": 41, "text": "Entropy measures information.", "score": 0.77, "math_heavy": False, "low_quality": False},
    ]
    monkeypatch.setattr("backend.app.retrieval.retrieve.retrieve_baseline_chunks", lambda *a, **k: list(vec_hits))
    monkeypatch.setattr("backend.app.retrieval.hybrid.retrieve_baseline_chunks", lambda *a, **k: list(vec_hits))
    monkeypatch.setattr(
        "backend.app.retrieval.retrieve.rerank_chunks",
        lambda q, cands, **kw: ([dict(cands[-1])], {"reranked": True, "cache_hit": False}),
    )

    cfg = Settings(TOP_K_RERANK=2, TOP_K_RETRIEVE=5, CACHE_DIR=tmp_path)
    out_v, info_v = retrieve("Hamming", mode="vector", bm25_path=bm25_path, chunks_path=chunks_path, settings=cfg)
    assert info_v["mode"] == "vector" and info_v["reranked"] is False and len(out_v) == 2

    out_h, info_h = retrieve("Hamming", mode="hybrid", bm25_path=bm25_path, chunks_path=chunks_path, settings=cfg)
    assert info_h["mode"] == "hybrid" and info_h["reranked"] is False and len(out_h) == 2

    out_r, info_r = retrieve("Hamming", mode="hybrid_rerank", bm25_path=bm25_path, chunks_path=chunks_path, settings=cfg)
    assert info_r["mode"] == "hybrid_rerank" and info_r["reranked"] is True and len(out_r) == 1


def test_baseline_prompt_hash_frozen() -> None:
    """Guardrail test failing if the frozen baseline control-group prompt template ever drifts."""
    sample_chunks = [
        {
            "chunk_id": "c1",
            "file_name": "book.pdf",
            "chapter": "1 Source Coding",
            "page_start": 44,
            "page_end": 45,
            "text": "Entropy H(X) measures average self-information.",
        }
    ]
    msgs = build_baseline_prompt("What is entropy?", sample_chunks)
    msg_hash = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()
    src_hash = hashlib.sha256(inspect.getsource(build_baseline_prompt).encode()).hexdigest()
    assert msg_hash == "d22fbab220fc49cb6d420f2244bfffd74ebaf116080a5f23653006f0d33f0b9a"
    assert src_hash == "2cc8208d308a30381de345b847628b04e6465cc1b4b207851d04a96b74e90108"
