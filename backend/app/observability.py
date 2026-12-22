"""Langfuse v5 observability helpers with demo-mode source redaction and clean shutdown flush."""

from __future__ import annotations

import logging
import os
import threading
from contextlib import contextmanager
from typing import Any, Iterator

from backend.app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_LF_LOCK = threading.Lock()
_LF_CLIENT: Any | None = None
_LF_INITIALIZED: bool = False


def is_langfuse_active(settings: Settings | None = None) -> bool:
    """Return True only when Langfuse is enabled, non-stub, not under pytest, and both keys are set."""
    cfg = settings or get_settings()
    if cfg.LLM_STUB or os.getenv("LLM_STUB") == "1" or os.getenv("PYTEST_CURRENT_TEST"):
        return False
    if not cfg.LANGFUSE_ENABLED:
        return False
    return bool(cfg.LANGFUSE_PUBLIC_KEY.strip() and cfg.LANGFUSE_SECRET_KEY.strip())


def get_langfuse_client(settings: Settings | None = None) -> Any | None:
    """Return lazily initialized singleton `Langfuse` client, or `None` when inactive."""
    global _LF_CLIENT, _LF_INITIALIZED
    cfg = settings or get_settings()
    if not is_langfuse_active(cfg):
        return None
    with _LF_LOCK:
        if _LF_INITIALIZED:
            return _LF_CLIENT
        _LF_INITIALIZED = True
        try:
            from langfuse import Langfuse

            _LF_CLIENT = Langfuse(
                public_key=cfg.LANGFUSE_PUBLIC_KEY,
                secret_key=cfg.LANGFUSE_SECRET_KEY,
                host=cfg.LANGFUSE_HOST,
            )
        except Exception as exc:
            logger.warning("Langfuse initialization disabled due to error: %s", exc)
            _LF_CLIENT = None
        return _LF_CLIENT


@contextmanager
def observe_span(
    name: str,
    *,
    metadata: dict[str, Any] | None = None,
    settings: Settings | None = None,
) -> Iterator[Any | None]:
    """Open a Langfuse span when active, never swallowing body exceptions."""
    client = get_langfuse_client(settings)
    if client is None:
        yield None
        return
    try:
        cm = client.start_as_current_observation(
            as_type="span",
            name=name,
            metadata=metadata or {},
        )
        span = cm.__enter__()
    except Exception as exc:
        logger.debug("Langfuse span init skipped (%s): %s", name, exc)
        yield None
        return
    try:
        yield span
    finally:
        try:
            cm.__exit__(None, None, None)
        except Exception:
            pass


def record_generation_event(
    *,
    role: str,
    model: str,
    messages: list[dict[str, str]],
    output_preview: str,
    prompt_tokens: int,
    completion_tokens: int,
    reasoning_tokens: int,
    latency_s: float,
    cache_hit: bool,
    settings: Settings | None = None,
) -> None:
    """Record an LLM generation in Langfuse while redacting source text in `open` demo mode."""
    cfg = settings or get_settings()
    client = get_langfuse_client(cfg)
    if client is None:
        return

    demo_mode = cfg.KNOWLEDGE_BASE == "open"
    safe_input: Any = (
        {
            "redacted_in_demo_mode": True,
            "message_count": len(messages),
            "roles": [m.get("role", "") for m in messages],
        }
        if demo_mode
        else {"message_count": len(messages)}
    )
    safe_output: Any = (
        {"redacted_in_demo_mode": True, "output_chars": len(output_preview)}
        if demo_mode
        else output_preview[:500]
    )

    try:
        with client.start_as_current_observation(
            as_type="generation",
            name=f"llm.{role}",
            model=model,
            input=safe_input,
            output=safe_output,
            usage_details={
                "input": prompt_tokens,
                "output": completion_tokens + reasoning_tokens,
            },
            metadata={
                "role": role,
                "latency_s": latency_s,
                "cache_hit": cache_hit,
                "knowledge_base": cfg.KNOWLEDGE_BASE,
            },
        ):
            pass
    except Exception as exc:
        logger.debug("Langfuse generation event skipped: %s", exc)


def flush_observability() -> None:
    """Flush buffered Langfuse events cleanly during FastAPI shutdown."""
    global _LF_CLIENT
    if _LF_CLIENT is not None:
        try:
            _LF_CLIENT.flush()
        except Exception as exc:
            logger.debug("Langfuse flush error ignored: %s", exc)
