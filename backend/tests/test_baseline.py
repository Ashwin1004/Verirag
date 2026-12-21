"""Unit tests for Phase 2 LLM client, TPM limiter, disk cache, prompt builder, and citations."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import diskcache
import pytest
from pydantic import BaseModel

from backend.app.baseline import (
    build_baseline_prompt,
    format_citation_label,
    parse_citations,
)
from backend.app.config import Settings
from backend.app.llm import (
    RateLimiter,
    complete_structured,
    complete_text,
    strip_reasoning,
)


def _sample_chunks() -> list[dict]:
    """Create sample retrieved chunk dicts matching Pinecone metadata shape."""
    return [
        {
            "chunk_id": "c1",
            "score": 0.85,
            "file_name": "book.pdf",
            "title": "Info Theory",
            "chapter": "1 Source Coding",
            "page_number": 44,
            "page_start": 44,
            "page_end": 45,
            "text": "Entropy H(X) measures average self-information.",
            "math_heavy": True,
            "low_quality": False,
        },
        {
            "chunk_id": "c2",
            "score": 0.78,
            "file_name": "book.pdf",
            "title": "Info Theory",
            "chapter": "9 Cryptography",
            "page_number": 405,
            "page_start": 405,
            "page_end": 405,
            "text": "Playfair uses a 5x5 key matrix.",
            "math_heavy": False,
            "low_quality": False,
        },
    ]


def test_prompt_builder_includes_all_chunks_and_metadata() -> None:
    """build_baseline_prompt numbers every chunk without truncation and embeds chapter/pages."""
    chunks = _sample_chunks()
    messages = build_baseline_prompt("What is entropy?", chunks)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    user_msg = messages[1]["content"]
    assert "[1] Chapter: 1 Source Coding (pp.44-45)" in user_msg
    assert "[2] Chapter: 9 Cryptography (p.405)" in user_msg
    assert "Entropy H(X) measures average self-information." in user_msg
    assert "Playfair uses a 5x5 key matrix." in user_msg
    assert "Question: What is entropy?" in user_msg


def test_citation_parsing_and_formatting() -> None:
    """parse_citations extracts valid unique [n] markers in order and formats labels."""
    chunks = _sample_chunks()
    answer_text = "Entropy is uncertainty [1]. See also [2, 1] and invalid [99]."
    citations = parse_citations(answer_text, chunks)
    assert [c["n"] for c in citations] == [1, 2]
    assert citations[0]["chapter"] == "1 Source Coding"
    assert citations[0]["page_start"] == 44
    assert citations[0]["page_end"] == 45
    assert citations[0]["math_heavy"] is True

    label1 = format_citation_label(citations[0])
    label2 = format_citation_label(citations[1])
    assert "1 Source Coding, pp.44-45 (math-heavy)" in label1
    assert "9 Cryptography, p.405" in label2
    assert "(math-heavy)" not in label2


def test_rate_limiter_waits_with_fake_clock() -> None:
    """RateLimiter blocks and advances clock when 60s TPM window would be exceeded."""
    now = [100.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    limiter = RateLimiter(tpm_limit=8000, rpd_limit=100, clock=fake_clock, sleeper=fake_sleep)

    eid1 = limiter.acquire("m", 5000)
    assert sleeps == []
    limiter.update_actual_tokens("m", eid1, 4500)

    # Next request needs 4000 -> 4500 + 4000 = 8500 > 8000, so it must wait 60s.
    now[0] = 110.0
    limiter.acquire("m", 4000)
    assert len(sleeps) == 1
    assert pytest.approx(sleeps[0], abs=1e-6) == 50.0  # 100.0 + 60.0 - 110.0
    assert pytest.approx(now[0], abs=1e-6) == 160.0


def test_rate_limiter_rpd_cap() -> None:
    """RateLimiter raises RuntimeError once RPD limit is exhausted."""
    limiter = RateLimiter(tpm_limit=100000, rpd_limit=2, clock=lambda: 0.0, sleeper=lambda _: None)
    limiter.acquire("m", 100)
    limiter.acquire("m", 100)
    with pytest.raises(RuntimeError, match="daily request limit"):
        limiter.acquire("m", 100)


def _mock_groq_response(text: str, prompt_toks: int = 50, comp_toks: int = 20, reason_toks: int = 5) -> SimpleNamespace:
    """Build a minimal mock object matching Groq ChatCompletion attributes."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
        usage=SimpleNamespace(
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=reason_toks),
        ),
    )


def test_disk_cache_hits_and_strips_reasoning(tmp_path: Path) -> None:
    """Repeated identical complete_text calls return cache_hit=True without calling Groq again."""
    cache = diskcache.Cache(str(tmp_path / "llm_cache"))
    settings = Settings(GROQ_API_KEY="test-key", CACHE_DIR=tmp_path)
    limiter = RateLimiter(tpm_limit=8000, rpd_limit=100, clock=lambda: 0.0, sleeper=lambda _: None)

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _mock_groq_response(
        "<think>hidden chain</think>\nEntropy measures uncertainty [1]."
    )

    msgs = [{"role": "user", "content": "Define entropy"}]
    res1 = complete_text(msgs, settings=settings, cache=cache, client=mock_client, limiter=limiter)
    res2 = complete_text(msgs, settings=settings, cache=cache, client=mock_client, limiter=limiter)

    assert res1.cache_hit is False
    assert res1.content == "Entropy measures uncertainty [1]."
    assert res1.reasoning_tokens == 5
    assert "<think>" not in res1.content

    assert res2.cache_hit is True
    assert res2.content == res1.content
    assert mock_client.chat.completions.create.call_count == 1
    cache.close()


class _JudgeVerdict(BaseModel):
    verdict: int
    reason: str


def test_structured_output_repair_retry(tmp_path: Path) -> None:
    """complete_structured repairs invalid JSON on first attempt and caches validated result."""
    cache = diskcache.Cache(str(tmp_path / "llm_cache"))
    settings = Settings(GROQ_API_KEY="test-key", CACHE_DIR=tmp_path)
    limiter = RateLimiter(tpm_limit=8000, rpd_limit=100, clock=lambda: 0.0, sleeper=lambda _: None)

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        _mock_groq_response("not valid json", prompt_toks=40, comp_toks=10, reason_toks=2),
        _mock_groq_response('{"verdict": 1, "reason": "Exact match."}', prompt_toks=60, comp_toks=15, reason_toks=3),
    ]

    msgs = [{"role": "user", "content": "Grade answer"}]
    res = complete_structured(
        msgs,
        _JudgeVerdict,
        role="judge",
        settings=settings,
        cache=cache,
        client=mock_client,
        limiter=limiter,
    )
    assert res.parsed.verdict == 1
    assert res.parsed.reason == "Exact match."
    assert res.prompt_tokens == 100
    assert res.completion_tokens == 25
    assert mock_client.chat.completions.create.call_count == 2

    # Second identical call hits disk cache cleanly.
    res_cached = complete_structured(
        msgs,
        _JudgeVerdict,
        role="judge",
        settings=settings,
        cache=cache,
        client=mock_client,
        limiter=limiter,
    )
    assert res_cached.cache_hit is True
    assert mock_client.chat.completions.create.call_count == 2
    cache.close()


def test_strip_reasoning_helper() -> None:
    """strip_reasoning removes <think> tags and code fences."""
    assert strip_reasoning("<think>abc\ndef</think>\n```json\n{\"a\": 1}\n```") == '{"a": 1}'
