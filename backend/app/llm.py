"""Shared Groq LLM client with retry/backoff, disk caching, and TPM/RPD rate limiting."""

from __future__ import annotations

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

import diskcache
import groq
import tiktoken
from groq import Groq
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt
from tenacity.wait import wait_base

from backend.app.config import Settings, get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_RETRYABLE_EXCEPTIONS = (
    groq.RateLimitError,
    groq.APIConnectionError,
    groq.APITimeoutError,
    groq.InternalServerError,
)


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


class RateLimiter:
    """Thread-safe sliding-window TPM and RPD limiter per model (optionally disk-backed)."""

    def __init__(
        self,
        tpm_limit: int = 8000,
        rpd_limit: int = 100,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
        state_cache: diskcache.Cache | None = None,
    ) -> None:
        """Initialize limiter with configurable TPM/RPD limits and injectable clock."""
        self.tpm_limit = tpm_limit
        self.rpd_limit = rpd_limit
        self._clock = clock or time.time
        self._sleeper = sleeper or time.sleep
        self._state_cache = state_cache
        self._lock = threading.Lock()
        self._token_events: dict[str, deque[list[Any]]] = defaultdict(deque)
        self._request_events: dict[str, deque[float]] = defaultdict(deque)
        self._next_id = 0

    def _load_state(self, model: str) -> None:
        """Load persisted events for `model` when a disk state cache is configured."""
        if self._state_cache is None:
            return
        saved = self._state_cache.get(f"rl:{model}")
        if isinstance(saved, dict):
            self._token_events[model] = deque(saved.get("tokens", []))
            self._request_events[model] = deque(saved.get("requests", []))
            self._next_id = max(self._next_id, int(saved.get("next_id", 0)))

    def _save_state(self, model: str) -> None:
        """Persist current events for `model` when a disk state cache is configured."""
        if self._state_cache is None:
            return
        self._state_cache[f"rl:{model}"] = {
            "tokens": list(self._token_events[model]),
            "requests": list(self._request_events[model]),
            "next_id": self._next_id,
        }

    def _prune(self, model: str, now: float) -> None:
        """Drop expired 60-second token entries and 24-hour request entries."""
        tok_q = self._token_events[model]
        while tok_q and (now - tok_q[0][0]) >= 60.0:
            tok_q.popleft()
        req_q = self._request_events[model]
        while req_q and (now - req_q[0]) >= 86400.0:
            req_q.popleft()

    def acquire(self, model: str, estimated_tokens: int) -> int:
        """Reserve token and request capacity, sleeping until TPM capacity is free."""
        while True:
            wait_s = 0.0
            with self._lock:
                now = self._clock()
                self._load_state(model)
                self._prune(model, now)

                req_q = self._request_events[model]
                if self.rpd_limit > 0 and len(req_q) >= self.rpd_limit:
                    raise RuntimeError(
                        f"Groq daily request limit reached for '{model}' ({len(req_q)}/{self.rpd_limit} RPD)."
                    )

                tok_q = self._token_events[model]
                used_tokens = sum(entry[1] for entry in tok_q)

                if self.tpm_limit <= 0 or used_tokens + estimated_tokens <= self.tpm_limit:
                    self._next_id += 1
                    entry_id = self._next_id
                    tok_q.append([now, estimated_tokens, entry_id])
                    req_q.append(now)
                    self._save_state(model)
                    return entry_id

                if not tok_q:
                    logger.warning(
                        "Single request estimate (%d tokens) exceeds GROQ_TPM_LIMIT (%d) for %s; proceeding.",
                        estimated_tokens,
                        self.tpm_limit,
                        model,
                    )
                    self._next_id += 1
                    entry_id = self._next_id
                    tok_q.append([now, estimated_tokens, entry_id])
                    req_q.append(now)
                    self._save_state(model)
                    return entry_id

                freed = 0
                target_release = max(1, (used_tokens + estimated_tokens) - self.tpm_limit)
                release_ts = tok_q[0][0]
                for ts, tok_count, _eid in tok_q:
                    freed += tok_count
                    release_ts = ts
                    if freed >= target_release:
                        break
                wait_s = max(0.05, (release_ts + 60.0) - now)
                logger.warning(
                    "TPM limiter waiting %.2fs for %s (used=%d, need=%d, limit=%d)",
                    wait_s,
                    model,
                    used_tokens,
                    estimated_tokens,
                    self.tpm_limit,
                )

            self._sleeper(wait_s)

    def update_actual_tokens(self, model: str, entry_id: int, actual_tokens: int) -> None:
        """Replace the reserved estimate for `entry_id` with actual reported usage."""
        with self._lock:
            self._load_state(model)
            for entry in self._token_events[model]:
                if entry[2] == entry_id:
                    entry[1] = max(0, actual_tokens)
                    break
            self._save_state(model)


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
_RATE_LIMITERS: dict[tuple[int, int], RateLimiter] = {}


def get_llm_cache(cache_dir: Path | None = None) -> diskcache.Cache:
    """Return a shared diskcache Cache for LLM calls."""
    settings = get_settings()
    target_dir = (cache_dir or settings.CACHE_DIR) / "llm"
    with _CACHE_LOCK:
        if target_dir not in _CACHES:
            target_dir.mkdir(parents=True, exist_ok=True)
            _CACHES[target_dir] = diskcache.Cache(str(target_dir))
        return _CACHES[target_dir]


def get_rate_limiter(settings: Settings | None = None) -> RateLimiter:
    """Return a shared disk-backed RateLimiter configured from `Settings`."""
    cfg = settings or get_settings()
    key = (cfg.GROQ_TPM_LIMIT, cfg.GROQ_RPD_LIMIT)
    with _CACHE_LOCK:
        if key not in _RATE_LIMITERS:
            rl_dir = cfg.CACHE_DIR / "ratelimit"
            rl_dir.mkdir(parents=True, exist_ok=True)
            _RATE_LIMITERS[key] = RateLimiter(
                tpm_limit=cfg.GROQ_TPM_LIMIT,
                rpd_limit=cfg.GROQ_RPD_LIMIT,
                state_cache=diskcache.Cache(str(rl_dir)),
            )
        return _RATE_LIMITERS[key]


def get_groq_client(settings: Settings | None = None) -> Groq:
    """Create a Groq API client using credentials from `Settings`."""
    cfg = settings or get_settings()
    if not cfg.GROQ_API_KEY.strip():
        raise RuntimeError("GROQ_API_KEY is missing in .env")
    return Groq(api_key=cfg.GROQ_API_KEY)


def _resolve_model_params(
    role: Literal["pipeline", "judge"],
    settings: Settings,
    model: str | None,
    max_completion_tokens: int | None,
    reasoning_effort: str | None,
) -> tuple[str, int, str]:
    """Resolve `(model, max_completion_tokens, reasoning_effort)` by role from config."""
    if role == "judge":
        resolved_model = model or settings.JUDGE_MODEL
        resolved_max = max_completion_tokens or settings.JUDGE_MAX_COMPLETION_TOKENS
        resolved_effort = reasoning_effort or settings.JUDGE_REASONING_EFFORT
    else:
        resolved_model = model or settings.PIPELINE_MODEL
        resolved_max = max_completion_tokens or settings.PIPELINE_MAX_COMPLETION_TOKENS
        resolved_effort = reasoning_effort or settings.PIPELINE_REASONING_EFFORT
    return resolved_model, resolved_max, resolved_effort


def _call_groq_raw(
    client: Groq,
    limiter: RateLimiter,
    model: str,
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
        "model": model,
        "messages": messages,
        "max_completion_tokens": max_completion_tokens,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
    }
    if "qwen" in model.lower() and reasoning_effort != "none":
        kwargs["reasoning_format"] = "hidden"
    if response_format is not None:
        kwargs["response_format"] = response_format

    @retry(
        retry=retry_if_exception_type(_RETRYABLE_EXCEPTIONS),
        wait=_WaitRetryAfterOrExponential(min_wait=1.0, max_wait=60.0),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _invoke() -> Any:
        entry_id = limiter.acquire(model, estimated_total)
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception:
            limiter.update_actual_tokens(model, entry_id, 0)
            raise
        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        limiter.update_actual_tokens(model, entry_id, p_tok + c_tok)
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
            f"Empty completion from '{model}' (finish_reason={finish_reason}, "
            f"completion_tokens={completion_tokens}, reasoning_tokens={reasoning_tokens})"
        )
    return cleaned, prompt_tokens, completion_tokens, reasoning_tokens, elapsed


def complete_text(
    messages: list[dict[str, str]],
    *,
    role: Literal["pipeline", "judge"] = "pipeline",
    model: str | None = None,
    temperature: float = 0.0,
    max_completion_tokens: int | None = None,
    reasoning_effort: str | None = None,
    use_cache: bool = True,
    settings: Settings | None = None,
    cache: diskcache.Cache | None = None,
    client: Groq | None = None,
    limiter: RateLimiter | None = None,
) -> LLMResult:
    """Run a plain-text Groq completion with disk caching, backoff, and TPM limiting."""
    cfg = settings or get_settings()
    resolved_model, resolved_max, resolved_effort = _resolve_model_params(
        role, cfg, model, max_completion_tokens, reasoning_effort
    )
    params = {
        "temperature": temperature,
        "max_completion_tokens": resolved_max,
        "reasoning_effort": resolved_effort,
        "mode": "text",
    }
    cache_store = cache if cache is not None else get_llm_cache(cfg.CACHE_DIR)
    key = build_cache_key(resolved_model, messages, params)

    if use_cache and key in cache_store:
        cached = cache_store[key]
        logger.info("LLM cache HIT (model=%s, key=%s)", resolved_model, key[:10])
        return LLMResult(
            content=cached["content"],
            model=resolved_model,
            latency_s=0.0,
            prompt_tokens=cached["prompt_tokens"],
            completion_tokens=cached["completion_tokens"],
            reasoning_tokens=cached["reasoning_tokens"],
            cache_hit=True,
        )

    groq_client = client or get_groq_client(cfg)
    rate_limiter = limiter or get_rate_limiter(cfg)
    content, p_tok, c_tok, r_tok, elapsed = _call_groq_raw(
        client=groq_client,
        limiter=rate_limiter,
        model=resolved_model,
        messages=messages,
        max_completion_tokens=resolved_max,
        reasoning_effort=resolved_effort,
        temperature=temperature,
        response_format=None,
        encoding_name=cfg.TIKTOKEN_ENCODING,
    )

    if use_cache:
        cache_store[key] = {
            "content": content,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "reasoning_tokens": r_tok,
        }

    return LLMResult(
        content=content,
        model=resolved_model,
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
    role: Literal["pipeline", "judge"] = "pipeline",
    model: str | None = None,
    temperature: float = 0.0,
    max_completion_tokens: int | None = None,
    reasoning_effort: str | None = None,
    use_cache: bool = True,
    settings: Settings | None = None,
    cache: diskcache.Cache | None = None,
    client: Groq | None = None,
    limiter: RateLimiter | None = None,
) -> StructuredLLMResult[T]:
    """Run a JSON completion validated against `response_model` with 1 repair retry."""
    cfg = settings or get_settings()
    resolved_model, resolved_max, resolved_effort = _resolve_model_params(
        role, cfg, model, max_completion_tokens, reasoning_effort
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
    key = build_cache_key(resolved_model, messages, params)

    if use_cache and key in cache_store:
        cached = cache_store[key]
        logger.info("LLM structured cache HIT (model=%s, key=%s)", resolved_model, key[:10])
        parsed = response_model.model_validate(cached["parsed"])
        return StructuredLLMResult(
            parsed=parsed,
            raw_content=cached["raw_content"],
            model=resolved_model,
            latency_s=0.0,
            prompt_tokens=cached["prompt_tokens"],
            completion_tokens=cached["completion_tokens"],
            reasoning_tokens=cached["reasoning_tokens"],
            cache_hit=True,
        )

    groq_client = client or get_groq_client(cfg)
    rate_limiter = limiter or get_rate_limiter(cfg)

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

    raw_text, p_tok, c_tok, r_tok, elapsed = _call_groq_raw(
        client=groq_client,
        limiter=rate_limiter,
        model=resolved_model,
        messages=augmented,
        max_completion_tokens=resolved_max,
        reasoning_effort=resolved_effort,
        temperature=temperature,
        response_format={"type": "json_object"},
        encoding_name=cfg.TIKTOKEN_ENCODING,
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
        raw_text, p2, c2, r2, e2 = _call_groq_raw(
            client=groq_client,
            limiter=rate_limiter,
            model=resolved_model,
            messages=repair_messages,
            max_completion_tokens=resolved_max,
            reasoning_effort=resolved_effort,
            temperature=temperature,
            response_format={"type": "json_object"},
            encoding_name=cfg.TIKTOKEN_ENCODING,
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

    return StructuredLLMResult(
        parsed=parsed,
        raw_content=raw_text,
        model=resolved_model,
        latency_s=round(elapsed, 4),
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        reasoning_tokens=r_tok,
        cache_hit=False,
    )
