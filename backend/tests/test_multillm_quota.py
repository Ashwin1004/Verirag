"""Unit tests for multi-provider LLM routing, per-model quota tracking, and budget estimation."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import diskcache
import pytest
from pydantic import BaseModel

from backend.app.config import Settings, get_role_model, get_role_models_map, parse_model_spec
from backend.app.llm import (
    PACIFIC_TZ,
    QuotaExhausted,
    RateLimiter,
    complete_structured,
    complete_text,
    get_model_rate_limiter,
    list_quota_statuses,
)
from evals.estimate_budget import estimate_budget
from evals.run_eval import run_evaluation


class _JudgeVerdict(BaseModel):
    verdict: int
    reason: str


def _mock_gemini_response(
    text: str,
    *,
    thoughts_text: str | None = None,
    prompt_toks: int = 80,
    cand_toks: int = 25,
    thought_toks: int = 12,
) -> SimpleNamespace:
    """Build a minimal mock matching `google.genai` GenerateContentResponse."""
    parts = []
    if thoughts_text:
        parts.append(SimpleNamespace(text=thoughts_text, thought=True))
    parts.append(SimpleNamespace(text=text, thought=False))
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=parts))],
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_toks,
            candidates_token_count=cand_toks,
            thoughts_token_count=thought_toks,
        ),
    )


def test_parse_model_spec_and_per_model_limits() -> None:
    """Model specs resolve provider+id cleanly and load per-model rate limit overrides."""
    assert parse_model_spec("openai/gpt-oss-20b") == ("groq", "openai/gpt-oss-20b")
    assert parse_model_spec("groq:openai/gpt-oss-20b") == ("groq", "openai/gpt-oss-20b")
    assert parse_model_spec("gemini:gemini-3.7-flash") == ("gemini", "gemini-3.7-flash")
    assert parse_model_spec("gemini-3.7-flash") == ("gemini", "gemini-3.7-flash")

    cfg = Settings(
        GROQ_TPM_LIMIT=8000,
        GROQ_RPD_LIMIT=100,
        GEMINI_RPM_LIMIT=10,
        GEMINI_TPM_LIMIT=250000,
        GEMINI_OUTPUT_TPM_LIMIT=20000,
        GEMINI_RPD_LIMIT=250,
        MODEL_RATE_LIMITS={
            "gemini:gemini-3.7-flash": {"rpm": 15, "rpd": 500},
        },
    )
    groq_lim = cfg.get_model_rate_limits("groq:openai/gpt-oss-20b")
    assert groq_lim == {"rpm": 0, "tpm": 8000, "output_tpm": 0, "rpd": 100}

    gem_lim = cfg.get_model_rate_limits("gemini:gemini-3.7-flash")
    assert gem_lim == {"rpm": 15, "tpm": 250000, "output_tpm": 20000, "rpd": 500}


def test_gemini_text_and_structured_repair_with_cache(tmp_path: Path) -> None:
    """Gemini provider handles text, thought stripping, structured JSON + repair, and disk cache."""
    cache = diskcache.Cache(str(tmp_path / "llm_cache"))
    settings = Settings(
        GEMINI_API_KEY="fake-gem-key",
        JUDGE_MODEL="gemini:gemini-3.7-flash",
        JUDGE_REASONING_EFFORT="none",
        JUDGE_MAX_COMPLETION_TOKENS=512,
        CACHE_DIR=tmp_path,
    )
    limiter = RateLimiter(tpm_limit=100000, rpd_limit=100, reset_policy="midnight_pacific", clock=lambda: 1000.0, sleeper=lambda _: None)

    mock_gem = MagicMock()
    mock_gem.models.generate_content.return_value = _mock_gemini_response(
        "<think>leak</think>\nParis is the capital.",
        thoughts_text="internal chain",
    )

    res1 = complete_text(
        [{"role": "user", "content": "Capital of France?"}],
        model="gemini:gemini-3.7-flash",
        settings=settings,
        cache=cache,
        client=mock_gem,
        limiter=limiter,
    )
    res2 = complete_text(
        [{"role": "user", "content": "Capital of France?"}],
        model="gemini:gemini-3.7-flash",
        settings=settings,
        cache=cache,
        client=mock_gem,
        limiter=limiter,
    )
    assert res1.cache_hit is False
    assert res1.model == "gemini:gemini-3.7-flash"
    assert res1.content == "Paris is the capital."
    assert res1.reasoning_tokens == 12
    assert res2.cache_hit is True
    assert mock_gem.models.generate_content.call_count == 1

    # Structured output with 1 invalid JSON followed by valid JSON repair
    mock_gem.models.generate_content.side_effect = [
        _mock_gemini_response("{bad json", prompt_toks=50, cand_toks=10, thought_toks=4),
        _mock_gemini_response('```json\n{"verdict": 1, "reason": "Supported."}\n```', prompt_toks=70, cand_toks=20, thought_toks=6),
    ]
    s_res = complete_structured(
        [{"role": "user", "content": "Judge this"}],
        _JudgeVerdict,
        role="judge",
        settings=settings,
        cache=cache,
        client=mock_gem,
        limiter=limiter,
    )
    assert s_res.parsed.verdict == 1
    assert s_res.parsed.reason == "Supported."
    assert s_res.prompt_tokens == 120
    assert s_res.completion_tokens == 30
    assert s_res.reasoning_tokens == 10
    assert mock_gem.models.generate_content.call_count == 3
    cache.close()


def test_per_model_rpm_and_output_tpm_waits_with_fake_clock() -> None:
    """RateLimiter enforces per-model RPM and output-TPM limits using fake clock/sleeper."""
    now = [1000.0]
    sleeps: list[float] = []

    def clock() -> float:
        return now[0]

    def sleeper(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    lim = RateLimiter(
        rpm_limit=2,
        tpm_limit=100000,
        output_tpm_limit=500,
        rpd_limit=100,
        reset_policy="midnight_pacific",
        clock=clock,
        sleeper=sleeper,
    )
    lim.acquire("gemini:m", estimated_tokens=300, estimated_output_tokens=200)
    now[0] = 1010.0
    lim.acquire("gemini:m", estimated_tokens=300, estimated_output_tokens=200)
    # 3rd request hits RPM=2 (1000.0 + 60.0 - 1010.0 = 50.0s wait)
    lim.acquire("gemini:m", estimated_tokens=100, estimated_output_tokens=50)
    assert len(sleeps) == 1
    assert pytest.approx(sleeps[0], abs=1e-6) == 50.0

    # Output-TPM check on a fresh minute
    now[0] = 2000.0
    sleeps.clear()
    lim.acquire("gemini:out", estimated_tokens=400, estimated_output_tokens=350)
    now[0] = 2015.0
    lim.acquire("gemini:out", estimated_tokens=400, estimated_output_tokens=300)  # 350+300=650 > 500 -> waits 45s
    assert len(sleeps) == 1
    assert pytest.approx(sleeps[0], abs=1e-6) == 45.0


def test_gemini_midnight_pacific_vs_groq_rolling_24h_and_disk_persistence(tmp_path: Path) -> None:
    """Gemini daily quota resets at 00:00 America/Los_Angeles and persists across reloads on disk."""
    rl_cache = diskcache.Cache(str(tmp_path / "rl"))

    # 2026-12-21 20:00:00 America/Los_Angeles (4 hours before midnight PT -> >300s wait)
    t_before = datetime.datetime(2026, 12, 21, 20, 0, 0, tzinfo=PACIFIC_TZ).timestamp()
    # 2026-12-22 00:02:00 America/Los_Angeles (after midnight PT!)
    t_after_pt = datetime.datetime(2026, 12, 22, 0, 2, 0, tzinfo=PACIFIC_TZ).timestamp()

    gem_lim = RateLimiter(
        tpm_limit=100000,
        rpd_limit=2,
        reset_policy="midnight_pacific",
        max_wait_seconds=300,
        clock=lambda: t_before,
        sleeper=lambda _: None,
        state_cache=rl_cache,
    )
    gem_lim.acquire("gemini:gemini-3.7-flash", 100)
    gem_lim.acquire("gemini:gemini-3.7-flash", 100)

    # Re-instantiate from same disk cache before midnight -> exhausted (>300s -> QuotaExhausted)
    gem_reloaded = RateLimiter(
        tpm_limit=100000,
        rpd_limit=2,
        reset_policy="midnight_pacific",
        max_wait_seconds=300,
        clock=lambda: t_before + 60,
        sleeper=lambda _: None,
        state_cache=rl_cache,
    )
    assert gem_reloaded.quota_status("gemini:gemini-3.7-flash")["used_today"] == 2
    assert gem_reloaded.quota_status("gemini:gemini-3.7-flash")["remaining_today"] == 0
    with pytest.raises(QuotaExhausted, match="daily request limit reached"):
        gem_reloaded.acquire("gemini:gemini-3.7-flash", 100)

    # After 00:00 Pacific -> resets cleanly to 0 used
    gem_next_day = RateLimiter(
        tpm_limit=100000,
        rpd_limit=2,
        reset_policy="midnight_pacific",
        clock=lambda: t_after_pt,
        sleeper=lambda _: None,
        state_cache=rl_cache,
    )
    assert gem_next_day.quota_status("gemini:gemini-3.7-flash")["used_today"] == 0
    assert gem_next_day.quota_status("gemini:gemini-3.7-flash")["remaining_today"] == 2

    # When wait to midnight is <= 300s, fake-clock sleeper advances across midnight cleanly
    short_now = [datetime.datetime(2026, 12, 21, 23, 58, 0, tzinfo=PACIFIC_TZ).timestamp()]
    short_sleeps: list[float] = []

    def advance_sleep(dt: float) -> None:
        short_sleeps.append(dt)
        short_now[0] += dt

    gem_short = RateLimiter(
        tpm_limit=100000,
        rpd_limit=1,
        reset_policy="midnight_pacific",
        max_wait_seconds=300,
        clock=lambda: short_now[0],
        sleeper=advance_sleep,
        state_cache=rl_cache,
    )
    gem_short.acquire("gemini:gemini-short", 100)
    gem_short.acquire("gemini:gemini-short", 100)
    assert len(short_sleeps) == 1
    assert 119.0 <= short_sleeps[0] <= 121.0
    assert gem_short.quota_status("gemini:gemini-short")["used_today"] == 1

    # Groq uses rolling 24h, so crossing midnight does NOT reset within <24h
    groq_lim = RateLimiter(
        tpm_limit=8000,
        rpd_limit=2,
        reset_policy="rolling_24h",
        clock=lambda: t_before,
        sleeper=lambda _: None,
        state_cache=rl_cache,
    )
    groq_lim.acquire("groq:openai/gpt-oss-20b", 100)
    assert groq_lim.quota_status("groq:openai/gpt-oss-20b", now=t_after_pt)["used_today"] == 1
    assert groq_lim.quota_status("groq:openai/gpt-oss-20b", now=t_before + 86401.0)["used_today"] == 0
    rl_cache.close()


def test_per_model_limiters_isolated_and_budget_estimator(tmp_path: Path) -> None:
    """Pipeline and judge models get separate limiters; estimate_budget computes calls & days."""
    cfg = Settings(
        PIPELINE_MODEL="groq:openai/gpt-oss-20b",
        JUDGE_MODEL="gemini:gemini-3.7-flash",
        GROQ_RPD_LIMIT=100,
        GEMINI_RPD_LIMIT=250,
        MAX_RETRIES=2,
        CACHE_DIR=tmp_path,
    )
    p_lim = get_model_rate_limiter(cfg.PIPELINE_MODEL, cfg)
    j_lim = get_model_rate_limiter(cfg.JUDGE_MODEL, cfg)
    assert p_lim is not j_lim
    assert p_lim.reset_policy == "rolling_24h"
    assert j_lim.reset_policy == "midnight_pacific"

    statuses = {s["model"]: s for s in list_quota_statuses(cfg)}
    assert "groq:openai/gpt-oss-20b" in statuses
    assert "gemini:gemini-3.7-flash" in statuses

    ds_path = tmp_path / "dataset.jsonl"
    rows = (
        [{"id": f"b{i}", "category": "book", "split": "test", "question": "Q"} for i in range(14)]
        + [{"id": f"w{i}", "category": "web", "split": "test", "question": "Q"} for i in range(7)]
        + [{"id": f"u{i}", "category": "unanswerable", "split": "test", "question": "Q"} for i in range(7)]
    )
    ds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    budget = estimate_budget(
        variants=["baseline", "hybrid", "graded", "agentic"],
        split="test",
        dataset_path=ds_path,
        settings=cfg,
    )
    assert budget["dataset_total"] == 28
    assert budget["total_judge_calls"] == 28 * 4  # 112
    assert budget["breakdown"]["baseline"]["pipeline_max"] == 28
    assert budget["breakdown"]["graded"]["pipeline_max"] == 56
    assert budget["total_days_typical"] >= 2


def test_role_models_unset_limit_guard_and_quota_exhausted_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Per-role models route properly; unset limits block runs; QuotaExhausted saves partial results for resume."""
    cfg_default = Settings(PIPELINE_MODEL="groq:openai/gpt-oss-20b")
    for role in ("pipeline", "router", "grader", "rewrite", "generator"):
        assert get_role_model(role, cfg_default) == "groq:openai/gpt-oss-20b"  # type: ignore[arg-type]

    cfg_split = Settings(
        PIPELINE_MODEL="groq:openai/gpt-oss-20b",
        ROUTER_MODEL="gemini:gemini-3.8-flash",
        GRADER_MODEL="gemini:gemini-3.8-flash",
        REWRITE_MODEL="gemini:gemini-3.8-flash",
        JUDGE_MODEL="gemini:gemini-3.8-flash",
        CACHE_DIR=tmp_path,
    )
    assert get_role_models_map(cfg_split)["generator"] == "groq:openai/gpt-oss-20b"
    assert get_role_models_map(cfg_split)["router"] == "gemini:gemini-3.8-flash"

    # Unset Gemini limits -> must refuse unless allow_unset_limits=True
    assert set(cfg_split.get_missing_limits("gemini:gemini-3.8-flash")) == {"RPM", "TPM", "RPD"}
    with pytest.raises(RuntimeError, match="Refusing to run evaluation with unset limits"):
        run_evaluation(
            variant="baseline",
            split="test",
            settings=cfg_split,
            results_dir=tmp_path / "results",
        )

    # With all limits configured, test QuotaExhausted saves completed rows & resumes cleanly
    cfg_ok = Settings(
        PIPELINE_MODEL="groq:openai/gpt-oss-20b",
        ROUTER_MODEL="gemini:gemini-3.8-flash",
        GRADER_MODEL="gemini:gemini-3.8-flash",
        REWRITE_MODEL="gemini:gemini-3.8-flash",
        JUDGE_MODEL="gemini:gemini-3.8-flash",
        GEMINI_RPM_LIMIT=10,
        GEMINI_TPM_LIMIT=250000,
        GEMINI_RPD_LIMIT=250,
        CACHE_DIR=tmp_path,
    )

    ds_path = tmp_path / "dataset.jsonl"
    ds_rows = [
        {"id": "q1", "category": "book", "split": "test", "question": "Q1", "reference_answer": "A1"},
        {"id": "q2", "category": "book", "split": "test", "question": "Q2", "reference_answer": "A2"},
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in ds_rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        "evals.run_eval.load_eval_dataset",
        lambda **kwargs: list(ds_rows),
    )

    # Budget splits ROUTER/GRADER/REWRITE onto gemini:gemini-3.8-flash vs GENERATOR onto groq
    b_split = estimate_budget(
        variants=["baseline", "hybrid", "graded", "agentic"],
        split="test",
        dataset_path=ds_path,
        settings=cfg_ok,
    )
    assert b_split["model_summary"]["groq:openai/gpt-oss-20b"]["roles"] == ["generator"]
    assert sorted(b_split["model_summary"]["gemini:gemini-3.8-flash"]["roles"]) == [
        "grader",
        "judge",
        "rewrite",
        "router",
    ]

    # Limiter raises QuotaExhausted when wait exceeds QUOTA_MAX_WAIT_SECONDS (default 300)
    lim = RateLimiter(
        tpm_limit=8000,
        rpd_limit=1,
        reset_policy="midnight_pacific",
        max_wait_seconds=300,
        clock=lambda: 1000.0,
        sleeper=lambda _: None,
    )
    lim.acquire("gemini:gemini-3.8-flash", 100)
    with pytest.raises(QuotaExhausted) as exc_info:
        lim.acquire("gemini:gemini-3.8-flash", 100)
    assert exc_info.value.model == "gemini:gemini-3.8-flash"
    assert "PT" in exc_info.value.resets_at or "P" in exc_info.value.resets_at

    calls = [0]

    def fake_pipe(q: str) -> dict:
        calls[0] += 1
        if q == "Q2" and calls[0] == 2:
            raise QuotaExhausted("groq:openai/gpt-oss-20b", "2026-12-23 10:00:00 UTC")
        return {"answer": f"Ans for {q} [1]", "citations": [], "retrieved_chunks": []}

    def fake_eval(row: dict, pipe_out: dict) -> dict:
        return {
            "id": row["id"],
            "category": row["category"],
            "question": row["question"],
            "correct": 1,
            "faithful": 1,
            "refused": 0,
            "citation_compliant": 1,
            "retrieval_hit": 1,
            "latency_s": 0.1,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "estimated_cost_usd": 0.0,
        }

    res_dir = tmp_path / "results"
    with pytest.raises(QuotaExhausted):
        run_evaluation(
            variant="baseline",
            split="test",
            settings=cfg_ok,
            results_dir=res_dir,
            pipeline_fn_override=fake_pipe,
            eval_fn_override=fake_eval,
        )

    saved_files = list(res_dir.glob("baseline_test_*.json"))
    assert len(saved_files) == 1
    partial = json.loads(saved_files[0].read_text(encoding="utf-8"))
    assert [r["id"] for r in partial["results"]] == ["q1"]
    assert partial["models_by_role"]["router"] == "gemini:gemini-3.8-flash"
    assert partial["quota_exhausted"]["model"] == "groq:openai/gpt-oss-20b"

    # Resuming completes only q2
    resumed_path = run_evaluation(
        variant="baseline",
        split="test",
        resume_path=saved_files[0],
        settings=cfg_ok,
        results_dir=res_dir,
        pipeline_fn_override=fake_pipe,
        eval_fn_override=fake_eval,
    )
    final_data = json.loads(resumed_path.read_text(encoding="utf-8"))
    assert [r["id"] for r in final_data["results"]] == ["q1", "q2"]
