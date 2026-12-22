"""Mocked FastAPI TestClient tests for Phase 7 endpoints, limiters, SSE, and demo truncation."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.llm import QuotaExhausted
from backend.app.main import create_app, truncate_snippet_words


def _make_cfg(tmp_path: Path, **overrides: Any) -> Settings:
    tmp_path.mkdir(parents=True, exist_ok=True)
    examples_file = tmp_path / "examples.json"
    examples_file.write_text(
        json.dumps(
            {
                "generated_at": "2026-12-22T00:00:00Z",
                "knowledge_base": "open",
                "examples": [
                    {
                        "id": "ex1",
                        "question": "What is FIPS 203?",
                        "answer": "ML-KEM [1].",
                        "citations": [
                            {
                                "n": 1,
                                "title": "FIPS 203",
                                "text": " ".join([f"w{i}" for i in range(40)]),
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    defaults = {
        "KNOWLEDGE_BASE": "open",
        "CACHE_DIR": tmp_path / "cache",
        "EXAMPLES_PATH": examples_file,
        "API_MAX_INPUT_CHARS": 500,
        "API_RATE_LIMIT_RPM": 10,
        "DEMO_DAILY_QUESTION_CAP": 50,
        "SNIPPET_MAX_WORDS": 25,
        "LANGFUSE_ENABLED": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _fake_run(question: str, **_kwargs: Any) -> dict[str, Any]:
    long_source = " ".join([f"word{i}" for i in range(1, 51)])
    return {
        "answer": f"Grounded answer for {question} [1].",
        "retrieved_chunks": [{"text": long_source}],
        "citations": [
            {
                "n": 1,
                "source_type": "documents",
                "chapter": "Ch 1",
                "page_start": 3,
                "page_end": 3,
                "text": long_source,
            }
        ],
        "source_type": "documents",
        "final_status": "answered_docs",
        "confidence": "high",
        "confidence_reasons": ["Grader passed on first attempt"],
        "guard_risk": "LOW",
        "hardened_mode": False,
        "retry_count": 0,
        "latency_s": 0.12,
        "trace": [{"node": "guardrail", "decision": "LOW"}],
    }


def test_health_info_examples_and_security_headers(tmp_path: Path):
    cfg = _make_cfg(tmp_path)
    app = create_app(
        settings=cfg,
        run_fn=_fake_run,
        pinecone_probe_fn=lambda _c: {"status": "ok", "vector_count": 42},
    )
    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["pinecone"]["vector_count"] == 42
    assert h.headers["X-Frame-Options"] == "DENY"
    assert h.headers["X-Content-Type-Options"] == "nosniff"
    assert "X-Request-ID" in h.headers

    info = client.get("/api/info")
    assert info.status_code == 200
    assert info.json()["knowledge_base"] == "open"
    assert info.json()["snippet_max_words"] == 25

    ex = client.get("/api/examples")
    assert ex.status_code == 200
    snippet = ex.json()["examples"][0]["citations"][0]["snippet"]
    # 25 words + "..."
    assert len(snippet.removesuffix(" ...").split()) <= 25


def test_ask_sync_input_validation_and_25_word_truncation(tmp_path: Path):
    cfg = _make_cfg(tmp_path, API_MAX_INPUT_CHARS=20)
    app = create_app(settings=cfg, run_fn=_fake_run)
    client = TestClient(app)

    too_long = client.post("/api/ask/sync", json={"question": "x" * 25})
    assert too_long.status_code == 422

    ok = client.post("/api/ask/sync", json={"question": "What is ML-KEM?"})
    assert ok.status_code == 200
    data = ok.json()
    assert data["final_status"] == "answered_docs"
    snippet = data["citations"][0]["snippet"]
    assert len(snippet.removesuffix(" ...").split()) == 25


def test_ip_rate_limit_and_trust_proxy(tmp_path: Path):
    now = [1000.0]
    cfg = _make_cfg(tmp_path, API_RATE_LIMIT_RPM=2, TRUST_PROXY=True)
    app = create_app(settings=cfg, run_fn=_fake_run, ip_clock=lambda: now[0])
    client = TestClient(app)

    assert client.post("/api/ask/sync", json={"question": "q1"}, headers={"X-Forwarded-For": "1.2.3.4"}).status_code == 200
    assert client.post("/api/ask/sync", json={"question": "q2"}, headers={"X-Forwarded-For": "1.2.3.4"}).status_code == 200
    blocked = client.post("/api/ask/sync", json={"question": "q3"}, headers={"X-Forwarded-For": "1.2.3.4"})
    assert blocked.status_code == 429
    assert "Retry-After" in blocked.headers

    # Different proxied IP still allowed
    other = client.post("/api/ask/sync", json={"question": "q4"}, headers={"X-Forwarded-For": "9.9.9.9"})
    assert other.status_code == 200

    # After 61s window slides
    now[0] += 61.0
    assert client.post("/api/ask/sync", json={"question": "q5"}, headers={"X-Forwarded-For": "1.2.3.4"}).status_code == 200


def test_daily_cap_and_quota_exhausted_return_503(tmp_path: Path):
    cfg = _make_cfg(tmp_path, DEMO_DAILY_QUESTION_CAP=1)
    fixed_now = datetime.datetime(2026, 12, 22, 12, 0, tzinfo=datetime.timezone.utc)
    app = create_app(settings=cfg, run_fn=_fake_run, utc_now_fn=lambda: fixed_now)
    client = TestClient(app)

    assert client.post("/api/ask/sync", json={"question": "first"}).status_code == 200
    capped = client.post("/api/ask/sync", json={"question": "second"})
    assert capped.status_code == 503
    assert "Retry-After" in capped.headers

    def _raise_quota(_q: str, **_kw: Any) -> dict[str, Any]:
        raise QuotaExhausted("gemini:gemini-3.8-flash", "2026-12-23T08:00:00Z", wait_seconds=1200.0)

    app_q = create_app(settings=_make_cfg(tmp_path / "q2", DEMO_DAILY_QUESTION_CAP=10), run_fn=_raise_quota)
    res_q = TestClient(app_q).post("/api/ask/sync", json={"question": "quota?"})
    assert res_q.status_code == 503
    assert res_q.headers["Retry-After"] == "1200"


def test_sse_stream_emits_trace_answer_and_done(tmp_path: Path):
    def _fake_stream(question: str, **_kw: Any):
        yield {"guardrail": {"guard_risk": "LOW", "trace": [{"node": "guardrail", "decision": "LOW"}]}}
        yield {
            "postprocess": {
                "answer": f"SSE answer for {question} [1]",
                "final_status": "answered_docs",
                "source_type": "documents",
                "confidence": "high",
                "confidence_reasons": ["ok"],
                "citations": [{"n": 1, "text": "short source"}],
                "trace": [
                    {"node": "guardrail", "decision": "LOW"},
                    {"node": "postprocess", "decision": "answered_docs"},
                ],
            }
        }

    app = create_app(settings=_make_cfg(tmp_path), stream_fn=_fake_stream)
    client = TestClient(app)
    events: list[str] = []
    with client.stream("POST", "/api/ask", json={"question": "Stream test?"}) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("event: "):
                events.append(line.removeprefix("event: "))

    assert "trace" in events
    assert "answer" in events
    assert events[-1] == "done"
    assert truncate_snippet_words("one two three", 2) == "one two ..."
