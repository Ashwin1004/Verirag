"""Unit tests for P9 observability/secret scanner and L1 stub mode + LRU embedding cache."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np

from backend.app.config import Settings
from backend.app.graph.builder_v2 import run_agent_v2
from backend.app.observability import is_langfuse_active, record_generation_event
from backend.app.retrieval.embeddings import clear_query_embedding_cache, embed_query
from scripts.check_no_secrets import scan_paths


def test_llm_stub_end_to_end_agent_v2_runs_without_api_calls(tmp_path: Path):
    cfg = Settings(
        LLM_STUB=True,
        KNOWLEDGE_BASE="open",
        CACHE_DIR=tmp_path / "cache",
        DATA_DIR=tmp_path / "data",
        PROCESSED_DIR=tmp_path / "processed",
        BM25_INDEX_PATH=str(tmp_path / "missing_bm25.pkl"),
    )
    # Stub query embedding so test runs offline without downloading ONNX model if uncached
    with patch("backend.app.retrieval.embeddings._embed_query_cached", return_value=tuple([0.1] * 384)):
        res = run_agent_v2("What is Shannon entropy?", settings=cfg, use_cache=False)

    assert res["final_status"] == "answered_docs"
    assert "[1]" in res["answer"]
    assert res["confidence"] in ("high", "medium", "low")

    with patch("backend.app.retrieval.embeddings._embed_query_cached", return_value=tuple([0.1] * 384)):
        hi_res = run_agent_v2("hii how are you", settings=cfg, use_cache=False)
    assert hi_res["final_status"] == "answered_direct"
    assert hi_res["citations"] == []
    assert "VeriRAG" in hi_res["answer"]


def test_query_embedding_lru_cache_hits():
    clear_query_embedding_cache()

    class _FakeEmbedder:
        def __init__(self) -> None:
            self.calls = 0

        def query_embed(self, query: str):
            self.calls += 1
            return [np.ones(4, dtype=np.float32)]

    fake = _FakeEmbedder()
    with patch("backend.app.retrieval.embeddings._get_embedder", return_value=fake):
        v1 = embed_query("entropy", model_name="fake-bge")
        v2 = embed_query("entropy", model_name="fake-bge")
        assert v1 == v2
        assert fake.calls == 1


def test_langfuse_inactive_by_default_and_redacts_open_mode():
    cfg_off = Settings(LANGFUSE_PUBLIC_KEY="", LANGFUSE_SECRET_KEY="", LLM_STUB=False)
    assert is_langfuse_active(cfg_off) is False

    captured: list[dict] = []

    class _FakeObs:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _FakeLangfuse:
        def start_as_current_observation(self, **kwargs):
            captured.append(kwargs)
            return _FakeObs()

    cfg_open = Settings(KNOWLEDGE_BASE="open", LANGFUSE_ENABLED=True, LANGFUSE_PUBLIC_KEY="pk", LANGFUSE_SECRET_KEY="sk", LLM_STUB=False)
    with patch("backend.app.observability.get_langfuse_client", return_value=_FakeLangfuse()):
        record_generation_event(
            role="generator",
            model="groq:test",
            messages=[{"role": "user", "content": "SECRET TEXTBOOK PASSAGE"}],
            output_preview="SECRET OUTPUT",
            prompt_tokens=10,
            completion_tokens=5,
            reasoning_tokens=0,
            latency_s=0.1,
            cache_hit=False,
            settings=cfg_open,
        )
    assert len(captured) == 1
    assert captured[0]["input"]["redacted_in_demo_mode"] is True
    assert captured[0]["output"]["redacted_in_demo_mode"] is True


def test_secret_scanner_flags_leaked_key_and_passes_clean(tmp_path: Path):
    clean = tmp_path / "clean.py"
    clean.write_text("API_KEY = ''\n", encoding="utf-8")
    dirty = tmp_path / "leak.txt"
    fake_prefix = "gsk_"
    dirty.write_text(f"token = {fake_prefix}1234567890abcdefghijklmnop\n", encoding="utf-8")

    assert scan_paths([clean], root=tmp_path) == []
    hits = scan_paths([clean, dirty], root=tmp_path)
    assert len(hits) == 1
    assert hits[0]["rule"] == "groq_key"
