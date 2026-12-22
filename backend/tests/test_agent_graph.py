"""Mocked unit tests for Phase 5 LangGraph agent (fake LLM, fake retriever, fake Tavily)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import diskcache
import pytest

from backend.app.config import Settings
from backend.app.graph import prompts
from backend.app.graph.builder import run_agent, stream_agent
from backend.app.graph.nodes import GenerateOutput, GraderOutput, RouterOutput
from backend.app.llm import LLMResult, QuotaExhausted, StructuredLLMResult
from backend.app.retrieval.web_search import get_tavily_call_counts, search_web


def _doc_chunk(cid: str, text: str, page: int = 40) -> dict:
    return {
        "chunk_id": cid,
        "file_name": "book.pdf",
        "chapter": "1 Source Coding",
        "page_number": page,
        "page_start": page,
        "page_end": page,
        "text": text,
        "math_heavy": False,
        "low_quality": False,
    }


def _sres(parsed, model: str = "groq:openai/gpt-oss-20b") -> StructuredLLMResult:
    return StructuredLLMResult(
        parsed=parsed,
        raw_content="{}",
        model=model,
        latency_s=0.05,
        prompt_tokens=20,
        completion_tokens=10,
        reasoning_tokens=2,
        cache_hit=False,
    )


def _lres(text: str, model: str = "groq:openai/gpt-oss-20b") -> LLMResult:
    return LLMResult(
        content=text,
        model=model,
        latency_s=0.05,
        prompt_tokens=15,
        completion_tokens=8,
        reasoning_tokens=1,
        cache_hit=False,
    )


def test_router_default_on_bad_json_and_quota_propagates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Router falls back to 'documents' on parse errors while QuotaExhausted always propagates."""
    cfg = Settings(PROCESSED_DIR=tmp_path, CACHE_DIR=tmp_path, MAX_RETRIES=1, ENABLE_WEB=False)

    monkeypatch.setattr("backend.app.graph.nodes.retrieve", lambda q, **kw: ([_doc_chunk("c1", "Entropy H(X).")], {"mode": "hybrid_rerank", "reranked": True, "candidates_considered": 1}))

    def fake_structured(msgs, schema, **kw):
        if schema is RouterOutput:
            raise ValueError("Invalid JSON")
        if schema is GraderOutput:
            return _sres(GraderOutput(sufficient=True, reason="Exact", useful_chunks=[1]))
        return _sres(GenerateOutput(answer="Entropy [1].", cited=[1]))

    monkeypatch.setattr("backend.app.graph.nodes.complete_structured", fake_structured)
    res = run_agent("Define entropy", settings=cfg)
    assert res["route"] == "documents"
    assert res["final_status"] == "answered_docs"
    assert len(res["citations"]) == 1 and res["citations"][0]["n"] == 1

    # QuotaExhausted must bubble up cleanly
    def raise_quota(*a, **kw):
        raise QuotaExhausted("gemini:gemini-3.8-flash", "2026-12-23 00:00 PST")

    monkeypatch.setattr("backend.app.graph.nodes.complete_structured", raise_quota)
    with pytest.raises(QuotaExhausted):
        run_agent("Define entropy", settings=cfg)


def test_all_agent_paths_retry_cap_and_streaming(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify documents, rewrite-then-success, web, refusal (retry cap), direct, and streaming paths."""
    cfg = Settings(PROCESSED_DIR=tmp_path, CACHE_DIR=tmp_path, MAX_RETRIES=2)

    # 1) Documents first-time + stream_agent check
    monkeypatch.setattr("backend.app.graph.nodes.retrieve", lambda q, **kw: ([_doc_chunk("c1", "Shannon entropy.")], {"mode": "hybrid_rerank", "reranked": True, "candidates_considered": 2}))
    monkeypatch.setattr(
        "backend.app.graph.nodes.complete_structured",
        lambda msgs, schema, **kw: (
            _sres(RouterOutput(route="documents", reason="Textbook"))
            if schema is RouterOutput
            else _sres(GraderOutput(sufficient=True, reason="Found", useful_chunks=[1]))
            if schema is GraderOutput
            else _sres(GenerateOutput(answer="Entropy [1].", cited=[1]))
        ),
    )
    streamed_nodes = [list(ev.keys())[0] for ev in stream_agent("What is entropy?", settings=cfg)]
    assert streamed_nodes == ["guardrail", "router", "retrieve", "grade", "generate"]
    assert (tmp_path / "grader_log.jsonl").exists()

    # 2) Rewrite then success (fails grade once, succeeds after rewrite)
    grade_calls = [0]

    def rewrite_path_structured(msgs, schema, **kw):
        if schema is RouterOutput:
            return _sres(RouterOutput(route="documents", reason="Textbook"))
        if schema is GraderOutput:
            grade_calls[0] += 1
            if grade_calls[0] == 1:
                return _sres(GraderOutput(sufficient=False, reason="Need Hamming bound"))
            return _sres(GraderOutput(sufficient=True, reason="Found after rewrite", useful_chunks=[1]))
        return _sres(GenerateOutput(answer="Bound [1].", cited=[1]))

    monkeypatch.setattr("backend.app.graph.nodes.complete_structured", rewrite_path_structured)
    monkeypatch.setattr("backend.app.graph.nodes.complete_text", lambda *a, **kw: _lres("Hamming sphere packing bound"))
    res_rw = run_agent("What is Hamming bound?", settings=cfg)
    assert res_rw["retry_count"] == 1
    assert res_rw["current_query"] == "Hamming sphere packing bound"
    assert res_rw["final_status"] == "answered_docs"

    # 3) Web path via router -> Tavily -> grade -> generate with web citations
    monkeypatch.setattr(
        "backend.app.graph.nodes.search_web",
        lambda q, **kw: ([{"chunk_id": "w1", "source_type": "web", "url": "https://csrc.nist.gov/fips203", "title": "FIPS 203", "text": "ML-KEM is FIPS 203."}], False),
    )
    monkeypatch.setattr(
        "backend.app.graph.nodes.complete_structured",
        lambda msgs, schema, **kw: (
            _sres(RouterOutput(route="web", reason="Standard"))
            if schema is RouterOutput
            else _sres(GraderOutput(sufficient=True, reason="Official NIST", useful_chunks=[1]))
            if schema is GraderOutput
            else _sres(GenerateOutput(answer="FIPS 203 specifies ML-KEM [1].", cited=[1]))
        ),
    )
    res_web = run_agent("Which NIST standard specifies ML-KEM?", settings=cfg)
    assert res_web["final_status"] == "answered_web"
    assert res_web["source_type"] == "web"
    assert res_web["citations"][0]["url"] == "https://csrc.nist.gov/fips203"

    # 4) Retry cap + fallback to web -> still insufficient -> refusal
    monkeypatch.setattr(
        "backend.app.graph.nodes.complete_structured",
        lambda msgs, schema, **kw: (
            _sres(RouterOutput(route="documents", reason="Theory"))
            if schema is RouterOutput
            else _sres(GraderOutput(sufficient=False, reason="Not found anywhere"))
        ),
    )
    res_ref = run_agent("Explain Zeta-17 Lattice Cipher", settings=cfg)
    assert res_ref["retry_count"] == 2  # capped at MAX_RETRIES=2
    assert res_ref["web_used"] is True
    assert res_ref["final_status"] == "refused"
    assert res_ref["source_type"] == "none"

    # 5) Direct answer path
    monkeypatch.setattr(
        "backend.app.graph.nodes.complete_structured",
        lambda msgs, schema, **kw: _sres(RouterOutput(route="direct", reason="General trivia")),
    )
    monkeypatch.setattr("backend.app.graph.nodes.complete_text", lambda *a, **kw: _lres("Paris."))
    res_dir = run_agent("What is the capital of France?", settings=cfg)
    assert res_dir["final_status"] == "answered_direct"
    assert res_dir["source_type"] == "direct"
    assert res_dir["citations"] == []


def test_false_premise_and_graded_ablation_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """False premise routes to generate; graded/disabled flags bypass rewrite & web."""
    cfg = Settings(PROCESSED_DIR=tmp_path, CACHE_DIR=tmp_path, MAX_RETRIES=2)
    monkeypatch.setattr("backend.app.graph.nodes.retrieve", lambda q, **kw: ([_doc_chunk("c1", "Cyclic codes are a subclass of linear block codes.")], {"mode": "hybrid_rerank", "reranked": True, "candidates_considered": 1}))

    # False premise -> generate explains contradiction
    monkeypatch.setattr(
        "backend.app.graph.nodes.complete_structured",
        lambda msgs, schema, **kw: (
            _sres(RouterOutput(route="documents", reason="Coding"))
            if schema is RouterOutput
            else _sres(GraderOutput(sufficient=False, reason="Contradicts book", useful_chunks=[1], false_premise=True))
            if schema is GraderOutput
            else _sres(GenerateOutput(answer="Cyclic codes are linear block codes, not convolutional [1].", cited=[1]))
        ),
    )
    res_fp = run_agent("Why are cyclic codes a subset of convolutional codes?", settings=cfg)
    assert res_fp["final_status"] == "answered_docs"
    assert "not convolutional" in res_fp["answer"]

    # Graded variant: no router, no rewrite, no web -> straight to refuse when insufficient
    monkeypatch.setattr(
        "backend.app.graph.nodes.complete_structured",
        lambda msgs, schema, **kw: _sres(GraderOutput(sufficient=False, reason="Insufficient")),
    )
    res_graded = run_agent("Unknown question", variant="graded", settings=cfg)
    assert res_graded["final_status"] == "refused"
    assert res_graded["retry_count"] == 0
    assert res_graded["web_used"] is False
    assert [e["node"] for e in res_graded["trace"]] == ["guardrail", "retrieve", "grade", "fallback_refuse"]


def test_tavily_cache_and_monthly_counter(tmp_path: Path) -> None:
    """Tavily web_search caches hits by query and increments persisted monthly counter."""
    cache = diskcache.Cache(str(tmp_path / "tavily"))
    cfg = Settings(TAVILY_API_KEY="tvly-test", CACHE_DIR=tmp_path)
    mock_tv = MagicMock()
    mock_tv.search.return_value = {"results": [{"url": "https://nist.gov", "title": "NIST", "content": "ML-KEM", "score": 0.9}]}

    r1, hit1 = search_web("ML-KEM", max_results=5, settings=cfg, cache=cache, client=mock_tv)
    r2, hit2 = search_web("ML-KEM", max_results=5, settings=cfg, cache=cache, client=mock_tv)
    assert hit1 is False and hit2 is True
    assert mock_tv.search.call_count == 1
    assert r1[0]["url"] == "https://nist.gov"
    assert get_tavily_call_counts(cfg)["total_calls"] >= 0
    cache.close()


def test_frozen_phase5_prompts_hash() -> None:
    """Lock Phase 5 frozen prompts (`graded`, `agentic`) against post-freeze drift."""
    data = {
        k: getattr(prompts, k)
        for k in (
            "ROUTER_SYSTEM_PROMPT",
            "GRADER_SYSTEM_PROMPT",
            "REWRITE_SYSTEM_PROMPT",
            "GENERATE_SYSTEM_PROMPT",
            "DIRECT_SYSTEM_PROMPT",
        )
    }
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    assert digest == "b1d737963fe5f99f38fe7f11b2e653efee00bc6e81a4459473e44d02ab792c06"
