"""Shared multi-provider LLM client (Groq + Gemini) with caching, backoff, and per-model quota tracking."""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import re
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Generic, Literal, TypeVar
from zoneinfo import ZoneInfo

import diskcache
import groq
import tiktoken
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from groq import Groq
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt
from tenacity.wait import wait_base

from backend.app.config import (
    Settings,
    get_role_model,
    get_settings,
    parse_model_spec,
)
from backend.app.observability import record_generation_event
from backend.app.stub import is_stub_mode, stub_structured_completion, stub_text_completion

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

PACIFIC_TZ = ZoneInfo("America/Los_Angeles")
_TRACKED_MODELS_KEY = "rl:__models__"

_GROQ_RETRYABLE_TYPES = (
    groq.RateLimitError,
    groq.APIConnectionError,
    groq.APITimeoutError,
    groq.InternalServerError,
)


def _is_retryable_error(exc: BaseException) -> bool:
    """Return True for transient Groq or Gemini errors (429, 5xx, network/timeouts)."""
    if isinstance(exc, _GROQ_RETRYABLE_TYPES):
        return True
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in (429, 500, 502, 503, 504)
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return False


def canonical_model_name(model_spec: str) -> str:
    """Normalize a model spec into `'provider:model_id'`."""
    provider, model_id = parse_model_spec(model_spec)
    return f"{provider}:{model_id}"


def _pacific_date_str(ts: float) -> str:
    """Return the `YYYY-MM-DD` date string in `America/Los_Angeles` for epoch `ts`."""
    return datetime.datetime.fromtimestamp(ts, tz=PACIFIC_TZ).date().isoformat()


def _next_pacific_midnight_ts(ts: float) -> float:
    """Return epoch timestamp of the next midnight in `America/Los_Angeles`."""
    dt = datetime.datetime.fromtimestamp(ts, tz=PACIFIC_TZ)
    next_day = dt.date() + datetime.timedelta(days=1)
    midnight = datetime.datetime(next_day.year, next_day.month, next_day.day, 0, 0, 0, tzinfo=PACIFIC_TZ)
    return midnight.timestamp()


@dataclass(slots=True)
class LLMResult:
    """Result returned by plain-text LLM completions."""

    content: str
    model: str
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cache_hit: bool


@dataclass(slots=True)
class StructuredLLMResult(Generic[T]):
    """Result returned by Pydantic-validated structured LLM completions."""

    parsed: T
    raw_content: str
    model: str
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cache_hit: bool


class QuotaExhausted(RuntimeError):
    """Raised when a model's daily or wait-capped quota is exhausted."""

    def __init__(
        self,
        model: str,
        resets_at: str,
        wait_seconds: float | None = None,
        message: str | None = None,
    ) -> None:
        """Record exhausted `model`, human-readable `resets_at`, and remaining seconds."""
        self.model = model
        self.resets_at = resets_at
        self.wait_seconds = wait_seconds
        default_msg = (
            f"Provider daily request limit reached for '{model}' (resets_at={resets_at})."
        )
        super().__init__(message or default_msg)


def _format_reset_ts(reset_ts: float, reset_policy: str) -> str:
    """Format an epoch reset timestamp in Pacific time (Gemini) or UTC ISO."""
    if reset_policy == "midnight_pacific":
        return datetime.datetime.fromtimestamp(reset_ts, tz=PACIFIC_TZ).strftime(
            "%Y-%m-%d %H:%M:%S %Z"
        )
    return datetime.datetime.fromtimestamp(reset_ts, tz=datetime.timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )


class RateLimiter:
    """Thread-safe per-model RPM, TPM, output-TPM, and daily RPD limiter (disk-backed)."""

    def __init__(
        self,
        tpm_limit: int = 8000,
        rpd_limit: int = 100,
        rpm_limit: int = 0,
        output_tpm_limit: int = 0,
        reset_policy: Literal["rolling_24h", "midnight_pacific"] = "rolling_24h",
        max_wait_seconds: int = 300,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
        state_cache: diskcache.Cache | None = None,
    ) -> None:
        """Initialize limiter with per-model RPM/TPM/output-TPM/RPD caps and reset policy."""
        self.tpm_limit = tpm_limit
        self.rpd_limit = rpd_limit
        self.rpm_limit = rpm_limit
        self.output_tpm_limit = output_tpm_limit
        self.reset_policy = reset_policy
        self.max_wait_seconds = max_wait_seconds
        self._clock = clock or time.time
        self._sleeper = sleeper or time.sleep
        self._state_cache = state_cache
        self._lock = threading.Lock()
        self._token_events: dict[str, deque[list[Any]]] = defaultdict(deque)
        self._output_token_events: dict[str, deque[list[Any]]] = defaultdict(deque)
        self._request_60s_events: dict[str, deque[float]] = defaultdict(deque)
        self._request_events: dict[str, deque[float]] = defaultdict(deque)
        self._daily_day: dict[str, str] = {}
        self._daily_count: dict[str, int] = defaultdict(int)
        self._next_id = 0

    def _load_state(self, model: str) -> None:
        """Load persisted events and daily count for `model` from disk."""
        if self._state_cache is None:
            return
        saved = self._state_cache.get(f"rl:{model}")
        if isinstance(saved, dict):
            self._token_events[model] = deque(saved.get("tokens", []))
            self._output_token_events[model] = deque(saved.get("output_tokens", []))
            self._request_60s_events[model] = deque(saved.get("requests_60s", []))
            self._request_events[model] = deque(saved.get("requests", []))
            if "daily_day" in saved:
                self._daily_day[model] = str(saved["daily_day"])
            self._daily_count[model] = int(saved.get("daily_count", len(self._request_events[model])))
            self._next_id = max(self._next_id, int(saved.get("next_id", 0)))

    def _save_state(self, model: str) -> None:
        """Persist current events, daily counts, and model registry to disk."""
        if self._state_cache is None:
            return
        self._state_cache[f"rl:{model}"] = {
            "tokens": list(self._token_events[model]),
            "output_tokens": list(self._output_token_events[model]),
            "requests_60s": list(self._request_60s_events[model]),
            "requests": list(self._request_events[model]),
            "daily_day": self._daily_day.get(model, ""),
            "daily_count": self._daily_count.get(model, 0),
            "reset_policy": self.reset_policy,
            "next_id": self._next_id,
        }
        tracked = list(self._state_cache.get(_TRACKED_MODELS_KEY, []) or [])
        if model not in tracked:
            tracked.append(model)
            self._state_cache[_TRACKED_MODELS_KEY] = tracked

    def _prune(self, model: str, now: float) -> bool:
        """Drop expired 60s window items and prune daily counters per reset policy."""
        changed = False
        tok_q = self._token_events[model]
        while tok_q and (now - tok_q[0][0]) >= 60.0:
            tok_q.popleft()
            changed = True

        out_q = self._output_token_events[model]
        while out_q and (now - out_q[0][0]) >= 60.0:
            out_q.popleft()
            changed = True

        req60_q = self._request_60s_events[model]
        while req60_q and (now - req60_q[0]) >= 60.0:
            req60_q.popleft()
            changed = True

        if self.reset_policy == "midnight_pacific":
            cur_day = _pacific_date_str(now)
            if self._daily_day.get(model) != cur_day:
                self._daily_day[model] = cur_day
                self._daily_count[model] = 0
                self._request_events[model].clear()
                changed = True
        else:
            req_q = self._request_events[model]
            while req_q and (now - req_q[0]) >= 86400.0:
                req_q.popleft()
                changed = True
            self._daily_count[model] = len(req_q)
        return changed

    def _daily_used(self, model: str) -> int:
        """Return requests used in the active daily window for `model`."""
        if self.reset_policy == "midnight_pacific":
            return int(self._daily_count.get(model, 0))
        return len(self._request_events[model])

    @staticmethod
    def _token_wait_s(
        q: deque[list[Any]],
        limit: int,
        needed: int,
        now: float,
    ) -> float:
        """Compute wait time until enough 60-second window tokens expire."""
        if limit <= 0 or needed <= 0 or not q:
            return 0.0
        used = sum(entry[1] for entry in q)
        if used + needed <= limit:
            return 0.0
        freed = 0
        target_release = max(1, (used + needed) - limit)
        release_ts = q[0][0]
        for ts, tok_count, _eid in q:
            freed += tok_count
            release_ts = ts
            if freed >= target_release:
                break
        return max(0.05, (release_ts + 60.0) - now)

    def acquire(
        self,
        model: str,
        estimated_tokens: int,
        estimated_output_tokens: int = 0,
    ) -> int:
        """Reserve RPM/TPM/output-TPM/RPD capacity, sleeping when a short window is full."""
        prev_now: float | None = None
        while True:
            wait_s = 0.0
            with self._lock:
                now = self._clock()
                if prev_now is not None and now <= prev_now:
                    raise QuotaExhausted(
                        model=model,
                        resets_at=_format_reset_ts(now + 60.0, self.reset_policy),
                        wait_seconds=60.0,
                        message=(
                            f"Clock did not advance after rate-limit sleep for '{model}'; "
                            "aborting to avoid infinite wait."
                        ),
                    )
                prev_now = now
                self._load_state(model)
                self._prune(model, now)

                used_today = self._daily_used(model)
                if self.rpd_limit > 0 and used_today >= self.rpd_limit:
                    if self.reset_policy == "midnight_pacific":
                        reset_ts = _next_pacific_midnight_ts(now)
                    else:
                        req_q = self._request_events[model]
                        reset_ts = (req_q[0] + 86400.0) if req_q else (now + 86400.0)
                    wait_needed = max(0.0, reset_ts - now)
                    resets_at_str = _format_reset_ts(reset_ts, self.reset_policy)
                    if self.max_wait_seconds <= 0 or wait_needed > self.max_wait_seconds:
                        raise QuotaExhausted(
                            model=model,
                            resets_at=resets_at_str,
                            wait_seconds=wait_needed,
                            message=(
                                f"Provider daily request limit reached for '{model}' "
                                f"({used_today}/{self.rpd_limit} RPD, reset={self.reset_policy}, "
                                f"resets_at={resets_at_str})."
                            ),
                        )
                    wait_s = wait_needed + 0.05
                else:
                    wait_rpm = 0.0
                    req60_q = self._request_60s_events[model]
                    if self.rpm_limit > 0 and len(req60_q) >= self.rpm_limit:
                        idx = len(req60_q) - self.rpm_limit
                        wait_rpm = max(0.05, (req60_q[idx] + 60.0) - now)

                    tok_q = self._token_events[model]
                    wait_tpm = self._token_wait_s(tok_q, self.tpm_limit, estimated_tokens, now)

                    out_q = self._output_token_events[model]
                    wait_out = self._token_wait_s(
                        out_q, self.output_tpm_limit, estimated_output_tokens, now
                    )

                    wait_s = max(wait_rpm, wait_tpm, wait_out)
                    if wait_s <= 0.0:
                        if self.tpm_limit > 0 and not tok_q and estimated_tokens > self.tpm_limit:
                            logger.warning(
                                "Single request estimate (%d tokens) exceeds TPM limit (%d) for %s; proceeding.",
                                estimated_tokens,
                                self.tpm_limit,
                                model,
                            )
                        self._next_id += 1
                        entry_id = self._next_id
                        tok_q.append([now, estimated_tokens, entry_id])
                        out_q.append([now, max(0, estimated_output_tokens), entry_id])
                        req60_q.append(now)
                        if self.reset_policy == "midnight_pacific":
                            self._daily_day[model] = _pacific_date_str(now)
                            self._daily_count[model] = used_today + 1
                        else:
                            self._request_events[model].append(now)
                            self._daily_count[model] = len(self._request_events[model])
                        self._save_state(model)
                        return entry_id

                    if self.max_wait_seconds > 0 and wait_s > self.max_wait_seconds:
                        reset_ts = now + wait_s
                        raise QuotaExhausted(
                            model=model,
                            resets_at=_format_reset_ts(reset_ts, self.reset_policy),
                            wait_seconds=wait_s,
                        )

                    logger.warning(
                        "Rate limiter waiting %.2fs for %s (rpm=%d/%s, tpm=%d/%s, out_tpm=%d/%s)",
                        wait_s,
                        model,
                        len(req60_q),
                        self.rpm_limit or "unset",
                        sum(e[1] for e in tok_q),
                        self.tpm_limit or "unset",
                        sum(e[1] for e in out_q),
                        self.output_tpm_limit or "unset",
                    )

            self._sleeper(wait_s)

    def update_actual_tokens(
        self,
        model: str,
        entry_id: int,
        actual_tokens: int,
        actual_output_tokens: int | None = None,
    ) -> None:
        """Replace reserved estimates for `entry_id` with actual reported token usage."""
        with self._lock:
            self._load_state(model)
            for entry in self._token_events[model]:
                if entry[2] == entry_id:
                    entry[1] = max(0, actual_tokens)
                    break
            if actual_output_tokens is not None:
                for entry in self._output_token_events[model]:
                    if entry[2] == entry_id:
                        entry[1] = max(0, actual_output_tokens)
                        break
            self._save_state(model)

    def quota_status(self, model: str, now: float | None = None) -> dict[str, Any]:
        """Return current daily and 60s quota usage for `model`."""
        with self._lock:
            ts = self._clock() if now is None else now
            self._load_state(model)
            if self._prune(model, ts):
                self._save_state(model)
            used = self._daily_used(model)
            remaining = max(0, self.rpd_limit - used) if self.rpd_limit > 0 else None
            if self.reset_policy == "midnight_pacific":
                next_reset_ts: float | None = _next_pacific_midnight_ts(ts)
            else:
                req_q = self._request_events[model]
                next_reset_ts = (req_q[0] + 86400.0) if req_q else None
            return {
                "model": model,
                "used_today": used,
                "rpd_limit": self.rpd_limit,
                "remaining_today": remaining,
                "rpm_limit": self.rpm_limit,
                "tpm_limit": self.tpm_limit,
                "output_tpm_limit": self.output_tpm_limit,
                "reset_policy": self.reset_policy,
                "next_reset_ts": next_reset_ts,
            }


class _WaitRetryAfterOrExponential(wait_base):
    """Wait using HTTP `retry-after` header if present, otherwise exponential backoff."""

    def __init__(self, min_wait: float = 1.0, max_wait: float = 60.0) -> None:
        """Initialize minimum and maximum backoff bounds in seconds."""
        self.min_wait = min_wait
        self.max_wait = max_wait

    def __call__(self, retry_state: Any) -> float:
        """Compute delay before the next retry attempt."""
        outcome = retry_state.outcome
        if outcome is not None and outcome.failed:
            exc = outcome.exception()
            response = getattr(exc, "response", None)
            headers = getattr(response, "headers", None)
            if headers:
                retry_after = headers.get("retry-after") or headers.get("Retry-After")
                if retry_after is not None:
                    try:
                        return min(self.max_wait, max(self.min_wait, float(retry_after) + 0.25))
                    except ValueError:
                        pass
        exp = self.min_wait * (2 ** max(0, retry_state.attempt_number - 1))
        return min(self.max_wait, exp)


def strip_reasoning(text: str) -> str:
    """Strip any `<think>...</think>` reasoning blocks and surrounding code fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def estimate_messages_tokens(
    messages: list[dict[str, str]],
    encoding_name: str = "cl100k_base",
) -> int:
    """Estimate prompt token count across chat messages."""
    enc = tiktoken.get_encoding(encoding_name)
    total = 8  # priming overhead
    for msg in messages:
        total += 4 + len(enc.encode(msg.get("role", ""))) + len(enc.encode(msg.get("content", "")))
    return total


def build_cache_key(
    model: str,
    messages: list[dict[str, str]],
    params: dict[str, Any],
) -> str:
    """Return a deterministic SHA-256 cache key for `(model, messages, params)`."""
    payload = json.dumps(
        {"model": model, "messages": messages, "params": params},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_CACHE_LOCK = threading.Lock()
_CACHES: dict[Path, diskcache.Cache] = {}
_RATE_LIMITERS: dict[tuple[str, int, int, int, int, str, int, Path], RateLimiter] = {}


def get_llm_cache(cache_dir: Path | None = None) -> diskcache.Cache:
    """Return a shared diskcache Cache for LLM calls."""
    settings = get_settings()
    target_dir = (cache_dir or settings.CACHE_DIR) / "llm"
    with _CACHE_LOCK:
        if target_dir not in _CACHES:
            target_dir.mkdir(parents=True, exist_ok=True)
            _CACHES[target_dir] = diskcache.Cache(str(target_dir))
        return _CACHES[target_dir]


def get_model_rate_limiter(
    model_spec: str | None = None,
    settings: Settings | None = None,
) -> RateLimiter:
    """Return a disk-backed RateLimiter scoped to a single model's limits & reset policy."""
    cfg = settings or get_settings()
    target_spec = model_spec or cfg.PIPELINE_MODEL
    provider, model_id = parse_model_spec(target_spec)
    canonical = f"{provider}:{model_id}"
    limits = cfg.get_model_rate_limits(canonical)
    reset_policy: Literal["rolling_24h", "midnight_pacific"] = (
        "midnight_pacific" if provider == "gemini" else "rolling_24h"
    )
    rl_dir = cfg.CACHE_DIR / "ratelimit"
    key = (
        canonical,
        limits["rpm"],
        limits["tpm"],
        limits["output_tpm"],
        limits["rpd"],
        reset_policy,
        cfg.QUOTA_MAX_WAIT_SECONDS,
        rl_dir,
    )
    with _CACHE_LOCK:
        if key not in _RATE_LIMITERS:
            rl_dir.mkdir(parents=True, exist_ok=True)
            _RATE_LIMITERS[key] = RateLimiter(
                tpm_limit=limits["tpm"],
                rpd_limit=limits["rpd"],
                rpm_limit=limits["rpm"],
                output_tpm_limit=limits["output_tpm"],
                reset_policy=reset_policy,
                max_wait_seconds=cfg.QUOTA_MAX_WAIT_SECONDS,
                state_cache=diskcache.Cache(str(rl_dir)),
            )
        return _RATE_LIMITERS[key]


def get_rate_limiter(
    settings: Settings | None = None,
    model: str | None = None,
) -> RateLimiter:
    """Backward-compatible helper returning the per-model limiter for `model` or PIPELINE_MODEL."""
    return get_model_rate_limiter(model_spec=model, settings=settings)


def list_quota_statuses(
    settings: Settings | None = None,
    now: float | None = None,
) -> list[dict[str, Any]]:
    """Return daily quota status dicts for all active role models and tracked models."""
    cfg = settings or get_settings()
    rl_dir = cfg.CACHE_DIR / "ratelimit"
    tracked: list[str] = []
    if rl_dir.exists():
        state_cache = diskcache.Cache(str(rl_dir))
        tracked = list(state_cache.get(_TRACKED_MODELS_KEY, []) or [])

    roles_by_model: dict[str, list[str]] = defaultdict(list)
    ordered: list[str] = []
    for role in ("pipeline", "router", "grader", "rewrite", "generator", "judge"):
        canon = canonical_model_name(get_role_model(role, cfg))  # type: ignore[arg-type]
        roles_by_model[canon].append(role)
        if canon not in ordered:
            ordered.append(canon)
    for m in tracked:
        if m not in ordered:
            ordered.append(m)

    rows: list[dict[str, Any]] = []
    for m in ordered:
        lim = get_model_rate_limiter(m, cfg)
        status = lim.quota_status(m, now=now)
        status["role"] = "+".join(roles_by_model[m]) if roles_by_model.get(m) else "tracked"
        status["missing_limits"] = cfg.get_missing_limits(m)
        rows.append(status)
    return rows


def get_groq_client(settings: Settings | None = None) -> Groq:
    """Create a Groq API client using credentials from `Settings`."""
    cfg = settings or get_settings()
    if not cfg.GROQ_API_KEY.strip():
        raise RuntimeError("GROQ_API_KEY is missing in .env")
    return Groq(api_key=cfg.GROQ_API_KEY)


def get_gemini_client(settings: Settings | None = None) -> genai.Client:
    """Create a Google GenAI client using `GEMINI_API_KEY` from `Settings`."""
    cfg = settings or get_settings()
    if not cfg.GEMINI_API_KEY.strip():
        raise RuntimeError("GEMINI_API_KEY is missing in .env")
    return genai.Client(api_key=cfg.GEMINI_API_KEY)


def _resolve_model_params(
    role: Literal["pipeline", "router", "grader", "rewrite", "generator", "judge"],
    settings: Settings,
    model: str | None,
    max_completion_tokens: int | None,
    reasoning_effort: str | None,
) -> tuple[str, int, str]:
    """Resolve `(model_spec, max_completion_tokens, reasoning_effort)` by role from config."""
    if role == "judge":
        resolved_model = model or get_role_model("judge", settings)
        resolved_max = max_completion_tokens or settings.JUDGE_MAX_COMPLETION_TOKENS
        resolved_effort = reasoning_effort or settings.JUDGE_REASONING_EFFORT
    else:
        resolved_model = model or get_role_model(role, settings)
        resolved_max = max_completion_tokens or settings.PIPELINE_MAX_COMPLETION_TOKENS
        resolved_effort = reasoning_effort or settings.PIPELINE_REASONING_EFFORT
    return resolved_model, resolved_max, resolved_effort


def _call_groq_raw(
    client: Any,
    limiter: RateLimiter,
    model_id: str,
    rate_limit_key: str,
    messages: list[dict[str, str]],
    max_completion_tokens: int,
    reasoning_effort: str,
    temperature: float,
    response_format: dict[str, Any] | None = None,
    encoding_name: str = "cl100k_base",
) -> tuple[str, int, int, int, float]:
    """Execute one rate-limited, retried Groq chat completion call."""
    prompt_est = estimate_messages_tokens(messages, encoding_name=encoding_name)
    estimated_total = prompt_est + max_completion_tokens

    kwargs: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_completion_tokens": max_completion_tokens,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
    }
    if "qwen" in model_id.lower() and reasoning_effort != "none":
        kwargs["reasoning_format"] = "hidden"
    if response_format is not None:
        kwargs["response_format"] = response_format

    @retry(
        retry=retry_if_exception(_is_retryable_error),
        wait=_WaitRetryAfterOrExponential(min_wait=1.0, max_wait=60.0),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _invoke() -> Any:
        entry_id = limiter.acquire(
            rate_limit_key,
            estimated_total,
            estimated_output_tokens=max_completion_tokens,
        )
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception:
            limiter.update_actual_tokens(rate_limit_key, entry_id, 0, 0)
            raise
        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        limiter.update_actual_tokens(rate_limit_key, entry_id, p_tok + c_tok, c_tok)
        return resp

    t0 = time.perf_counter()
    resp = _invoke()
    elapsed = time.perf_counter() - t0

    usage = getattr(resp, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    details = getattr(usage, "completion_tokens_details", None)
    reasoning_tokens = int(getattr(details, "reasoning_tokens", 0) or 0)

    raw_text = resp.choices[0].message.content or ""
    cleaned = strip_reasoning(raw_text)
    if not cleaned:
        finish_reason = getattr(resp.choices[0], "finish_reason", "unknown")
        raise RuntimeError(
            f"Empty completion from '{model_id}' (finish_reason={finish_reason}, "
            f"completion_tokens={completion_tokens}, reasoning_tokens={reasoning_tokens})"
        )
    return cleaned, prompt_tokens, completion_tokens, reasoning_tokens, elapsed


def _build_gemini_thinking_config(
    model_id: str,
    reasoning_effort: str,
) -> genai_types.ThinkingConfig | None:
    """Map reasoning effort to Google GenAI `ThinkingConfig` where supported."""
    low_id = model_id.lower()
    if "gemma" in low_id or reasoning_effort == "default":
        return None
    if "gemini-2.5" in low_id:
        if reasoning_effort == "none" and "pro" not in low_id:
            return genai_types.ThinkingConfig(thinking_budget=0, include_thoughts=False)
        return genai_types.ThinkingConfig(include_thoughts=False)
    effort_map = {
        "none": genai_types.ThinkingLevel.MINIMAL,
        "low": genai_types.ThinkingLevel.LOW,
        "medium": genai_types.ThinkingLevel.MEDIUM,
        "high": genai_types.ThinkingLevel.HIGH,
    }
    level = effort_map.get(reasoning_effort)
    if level is not None:
        return genai_types.ThinkingConfig(thinking_level=level, include_thoughts=False)
    return genai_types.ThinkingConfig(include_thoughts=False)


def _extract_gemini_text(resp: Any) -> str:
    """Extract non-thought text from a Google GenAI response."""
    candidates = getattr(resp, "candidates", None) or []
    parts_text: list[str] = []
    if candidates:
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            if getattr(part, "thought", False):
                continue
            txt = getattr(part, "text", None)
            if txt:
                parts_text.append(str(txt))
    joined = "".join(parts_text).strip()
    if not joined:
        joined = str(getattr(resp, "text", None) or "")
    return strip_reasoning(joined)


def _call_gemini_raw(
    client: Any,
    limiter: RateLimiter,
    model_id: str,
    rate_limit_key: str,
    messages: list[dict[str, str]],
    max_completion_tokens: int,
    reasoning_effort: str,
    temperature: float,
    json_mode: bool = False,
    encoding_name: str = "cl100k_base",
) -> tuple[str, int, int, int, float]:
    """Execute one rate-limited, retried Gemini `generate_content` call."""
    prompt_est = estimate_messages_tokens(messages, encoding_name=encoding_name)
    estimated_total = prompt_est + max_completion_tokens

    sys_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
    system_instruction = "\n\n".join(sys_parts) if sys_parts else None

    contents: list[genai_types.Content] = []
    for m in messages:
        role = m.get("role", "user")
        if role == "system":
            continue
        gem_role = "model" if role == "assistant" else "user"
        contents.append(
            genai_types.Content(
                role=gem_role,
                parts=[genai_types.Part.from_text(text=m.get("content", ""))],
            )
        )

    if "gemma" in model_id.lower() and system_instruction and contents:
        first_txt = contents[0].parts[0].text if contents[0].parts else ""
        contents[0] = genai_types.Content(
            role=contents[0].role,
            parts=[genai_types.Part.from_text(text=f"{system_instruction}\n\n{first_txt}")],
        )
        system_instruction = None

    cfg_kwargs: dict[str, Any] = {
        "temperature": temperature,
        "max_output_tokens": max_completion_tokens,
    }
    if system_instruction:
        cfg_kwargs["system_instruction"] = system_instruction
    if json_mode:
        cfg_kwargs["response_mime_type"] = "application/json"
    thinking_cfg = _build_gemini_thinking_config(model_id, reasoning_effort)
    if thinking_cfg is not None:
        cfg_kwargs["thinking_config"] = thinking_cfg

    gen_config = genai_types.GenerateContentConfig(**cfg_kwargs)

    @retry(
        retry=retry_if_exception(_is_retryable_error),
        wait=_WaitRetryAfterOrExponential(min_wait=1.0, max_wait=60.0),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _invoke() -> Any:
        entry_id = limiter.acquire(
            rate_limit_key,
            estimated_total,
            estimated_output_tokens=max_completion_tokens,
        )
        try:
            resp = client.models.generate_content(
                model=model_id,
                contents=contents,
                config=gen_config,
            )
        except Exception:
            limiter.update_actual_tokens(rate_limit_key, entry_id, 0, 0)
            raise
        usage = getattr(resp, "usage_metadata", None)
        p_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        c_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        t_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)
        out_tok = c_tok + t_tok
        limiter.update_actual_tokens(rate_limit_key, entry_id, p_tok + out_tok, out_tok)
        return resp

    t0 = time.perf_counter()
    resp = _invoke()
    elapsed = time.perf_counter() - t0

    usage = getattr(resp, "usage_metadata", None)
    prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    reasoning_tokens = int(getattr(usage, "thoughts_token_count", 0) or 0)

    cleaned = _extract_gemini_text(resp)
    if not cleaned:
        raise RuntimeError(
            f"Empty completion from '{model_id}' "
            f"(completion_tokens={completion_tokens}, reasoning_tokens={reasoning_tokens})"
        )
    return cleaned, prompt_tokens, completion_tokens, reasoning_tokens, elapsed


def _dispatch_raw(
    *,
    provider: Literal["groq", "gemini"],
    model_id: str,
    rate_limit_key: str,
    cfg: Settings,
    limiter: RateLimiter,
    client: Any | None,
    messages: list[dict[str, str]],
    max_completion_tokens: int,
    reasoning_effort: str,
    temperature: float,
    json_mode: bool,
) -> tuple[str, int, int, int, float]:
    """Dispatch raw LLM call to Groq or Gemini using shared limiter."""
    if provider == "gemini":
        gem_client = client or get_gemini_client(cfg)
        return _call_gemini_raw(
            client=gem_client,
            limiter=limiter,
            model_id=model_id,
            rate_limit_key=rate_limit_key,
            messages=messages,
            max_completion_tokens=max_completion_tokens,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            json_mode=json_mode,
            encoding_name=cfg.TIKTOKEN_ENCODING,
        )

    groq_client = client or get_groq_client(cfg)
    return _call_groq_raw(
        client=groq_client,
        limiter=limiter,
        model_id=model_id,
        rate_limit_key=rate_limit_key,
        messages=messages,
        max_completion_tokens=max_completion_tokens,
        reasoning_effort=reasoning_effort,
        temperature=temperature,
        response_format={"type": "json_object"} if json_mode else None,
        encoding_name=cfg.TIKTOKEN_ENCODING,
    )


def complete_text(
    messages: list[dict[str, str]],
    *,
    role: Literal["pipeline", "router", "grader", "rewrite", "generator", "judge"] = "pipeline",
    model: str | None = None,
    temperature: float = 0.0,
    max_completion_tokens: int | None = None,
    reasoning_effort: str | None = None,
    use_cache: bool = True,
    settings: Settings | None = None,
    cache: diskcache.Cache | None = None,
    client: Any | None = None,
    limiter: RateLimiter | None = None,
) -> LLMResult:
    """Run a plain-text completion (Groq or Gemini) with caching, backoff, and per-model quota limiting."""
    cfg = settings or get_settings()
    resolved_model, resolved_max, resolved_effort = _resolve_model_params(
        role, cfg, model, max_completion_tokens, reasoning_effort
    )
    provider, model_id = parse_model_spec(resolved_model)
    canonical = f"{provider}:{model_id}"

    if is_stub_mode(cfg) and client is None:
        content, p_tok, c_tok, elapsed = stub_text_completion(canonical, messages)
        return LLMResult(
            content=content,
            model=f"stub:{canonical}",
            latency_s=elapsed,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            reasoning_tokens=0,
            cache_hit=False,
        )

    params = {
        "temperature": temperature,
        "max_completion_tokens": resolved_max,
        "reasoning_effort": resolved_effort,
        "mode": "text",
    }
    cache_store = cache if cache is not None else get_llm_cache(cfg.CACHE_DIR)
    key = build_cache_key(canonical, messages, params)

    if use_cache and key in cache_store:
        cached = cache_store[key]
        logger.info("LLM cache HIT (model=%s, key=%s)", canonical, key[:10])
        return LLMResult(
            content=cached["content"],
            model=canonical,
            latency_s=0.0,
            prompt_tokens=cached["prompt_tokens"],
            completion_tokens=cached["completion_tokens"],
            reasoning_tokens=cached["reasoning_tokens"],
            cache_hit=True,
        )

    rate_limiter = limiter or get_model_rate_limiter(canonical, cfg)
    content, p_tok, c_tok, r_tok, elapsed = _dispatch_raw(
        provider=provider,
        model_id=model_id,
        rate_limit_key=canonical,
        cfg=cfg,
        limiter=rate_limiter,
        client=client,
        messages=messages,
        max_completion_tokens=resolved_max,
        reasoning_effort=resolved_effort,
        temperature=temperature,
        json_mode=False,
    )

    if use_cache:
        cache_store[key] = {
            "content": content,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "reasoning_tokens": r_tok,
        }

    record_generation_event(
        role=role,
        model=canonical,
        messages=messages,
        output_preview=content,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        reasoning_tokens=r_tok,
        latency_s=round(elapsed, 4),
        cache_hit=False,
        settings=cfg,
    )

    return LLMResult(
        content=content,
        model=canonical,
        latency_s=round(elapsed, 4),
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        reasoning_tokens=r_tok,
        cache_hit=False,
    )


def complete_structured(
    messages: list[dict[str, str]],
    response_model: type[T],
    *,
    role: Literal["pipeline", "router", "grader", "rewrite", "generator", "judge"] = "pipeline",
    model: str | None = None,
    temperature: float = 0.0,
    max_completion_tokens: int | None = None,
    reasoning_effort: str | None = None,
    use_cache: bool = True,
    settings: Settings | None = None,
    cache: diskcache.Cache | None = None,
    client: Any | None = None,
    limiter: RateLimiter | None = None,
) -> StructuredLLMResult[T]:
    """Run a JSON completion (Groq or Gemini) validated against `response_model` with 1 repair retry."""
    cfg = settings or get_settings()
    resolved_model, resolved_max, resolved_effort = _resolve_model_params(
        role, cfg, model, max_completion_tokens, reasoning_effort
    )
    provider, model_id = parse_model_spec(resolved_model)
    canonical = f"{provider}:{model_id}"

    if is_stub_mode(cfg) and client is None:
        parsed, raw_text, p_tok, c_tok, elapsed = stub_structured_completion(response_model, messages)
        return StructuredLLMResult(
            parsed=parsed,
            raw_content=raw_text,
            model=f"stub:{canonical}",
            latency_s=elapsed,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            reasoning_tokens=0,
            cache_hit=False,
        )

    schema = response_model.model_json_schema()
    params = {
        "temperature": temperature,
        "max_completion_tokens": resolved_max,
        "reasoning_effort": resolved_effort,
        "mode": "json",
        "schema": schema,
    }
    cache_store = cache if cache is not None else get_llm_cache(cfg.CACHE_DIR)
    key = build_cache_key(canonical, messages, params)

    if use_cache and key in cache_store:
        cached = cache_store[key]
        logger.info("LLM structured cache HIT (model=%s, key=%s)", canonical, key[:10])
        parsed = response_model.model_validate(cached["parsed"])
        return StructuredLLMResult(
            parsed=parsed,
            raw_content=cached["raw_content"],
            model=canonical,
            latency_s=0.0,
            prompt_tokens=cached["prompt_tokens"],
            completion_tokens=cached["completion_tokens"],
            reasoning_tokens=cached["reasoning_tokens"],
            cache_hit=True,
        )

    rate_limiter = limiter or get_model_rate_limiter(canonical, cfg)

    schema_instruction = (
        f"Respond ONLY with a valid JSON object matching this JSON Schema:\n"
        f"{json.dumps(schema, ensure_ascii=False)}"
    )
    augmented = list(messages)
    if augmented and augmented[0].get("role") == "system":
        augmented[0] = {
            "role": "system",
            "content": f"{augmented[0]['content']}\n\n{schema_instruction}",
        }
    else:
        augmented.insert(0, {"role": "system", "content": schema_instruction})

    raw_text, p_tok, c_tok, r_tok, elapsed = _dispatch_raw(
        provider=provider,
        model_id=model_id,
        rate_limit_key=canonical,
        cfg=cfg,
        limiter=rate_limiter,
        client=client,
        messages=augmented,
        max_completion_tokens=resolved_max,
        reasoning_effort=resolved_effort,
        temperature=temperature,
        json_mode=True,
    )

    try:
        parsed = response_model.model_validate_json(raw_text)
    except (ValidationError, ValueError) as err:
        logger.warning(
            "Structured output validation failed on first attempt (%s); running 1 repair retry.",
            type(err).__name__,
        )
        repair_messages = augmented + [
            {"role": "assistant", "content": raw_text},
            {
                "role": "user",
                "content": (
                    f"Your previous JSON was invalid: {err}. "
                    f"Return ONLY a corrected valid JSON object matching the schema."
                ),
            },
        ]
        raw_text, p2, c2, r2, e2 = _dispatch_raw(
            provider=provider,
            model_id=model_id,
            rate_limit_key=canonical,
            cfg=cfg,
            limiter=rate_limiter,
            client=client,
            messages=repair_messages,
            max_completion_tokens=resolved_max,
            reasoning_effort=resolved_effort,
            temperature=temperature,
            json_mode=True,
        )
        p_tok += p2
        c_tok += c2
        r_tok += r2
        elapsed += e2
        parsed = response_model.model_validate_json(raw_text)

    if use_cache:
        cache_store[key] = {
            "parsed": parsed.model_dump(),
            "raw_content": raw_text,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "reasoning_tokens": r_tok,
        }

    record_generation_event(
        role=role,
        model=canonical,
        messages=messages,
        output_preview=raw_text,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        reasoning_tokens=r_tok,
        latency_s=round(elapsed, 4),
        cache_hit=False,
        settings=cfg,
    )

    return StructuredLLMResult(
        parsed=parsed,
        raw_content=raw_text,
        model=canonical,
        latency_s=round(elapsed, 4),
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        reasoning_tokens=r_tok,
        cache_hit=False,
    )
