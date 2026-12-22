"""FastAPI backend for VeriRAG (Phase 7): SSE streaming, rate limits, and demo safeguards."""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import logging
import math
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import anyio
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from backend.app.config import Settings, get_role_models_map, get_settings
from backend.app.graph.builder_v2 import run_agent_v2, stream_agent_v2
from backend.app.llm import QuotaExhausted
from backend.app.observability import flush_observability, observe_span
from backend.app.retrieval.retrieve import resolve_namespace_and_bm25
from backend.app.stub import is_stub_mode

logger = logging.getLogger(__name__)


def truncate_snippet_words(text: str, max_words: int = 25) -> str:
    """Truncate source text to at most `max_words` words for snippet/copyright safety."""
    words = (text or "").split()
    if max_words <= 0 or len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + " ..."


def sanitize_citation(cit: dict[str, Any], settings: Settings) -> dict[str, Any]:
    """Serialize one citation safely, enforcing demo-mode <=25-word snippet limit."""
    limit = min(int(settings.SNIPPET_MAX_WORDS), 25) if settings.KNOWLEDGE_BASE == "open" else int(settings.SNIPPET_MAX_WORDS)
    raw_text = str(cit.get("snippet") or cit.get("text") or "")
    out: dict[str, Any] = {
        "n": int(cit.get("n") or 0),
        "source_type": str(cit.get("source_type") or "documents"),
        "file_name": str(cit.get("file_name") or ""),
        "chapter": str(cit.get("chapter") or ""),
        "page_start": int(cit.get("page_start") or 0),
        "page_end": int(cit.get("page_end") or cit.get("page_start") or 0),
        "chunk_id": str(cit.get("chunk_id") or ""),
        "title": str(cit.get("title") or ""),
        "url": str(cit.get("url") or ""),
        "math_heavy": bool(cit.get("math_heavy", False)),
        "low_quality": bool(cit.get("low_quality", False)),
        "snippet": truncate_snippet_words(raw_text, limit),
    }
    return out


def _cap_verbatim_overlap_in_answer(answer: str, sources: list[dict[str, Any]], max_words: int = 25) -> str:
    """In open/demo mode, ensure no >25 consecutive words of any source text appear verbatim in `answer`."""
    if not answer or not sources or max_words <= 0:
        return answer
    ans_words = answer.split()
    if len(ans_words) <= max_words:
        return answer

    window_len = max_words + 1
    source_ngrams: set[tuple[str, ...]] = set()
    for src in sources:
        s_words = [w.lower() for w in str(src.get("text") or "").split()]
        for i in range(0, max(0, len(s_words) - window_len + 1)):
            source_ngrams.add(tuple(s_words[i : i + window_len]))

    if not source_ngrams:
        return answer

    cleaned_words: list[str] = []
    i = 0
    while i < len(ans_words):
        if i + window_len <= len(ans_words):
            ng = tuple(w.lower() for w in ans_words[i : i + window_len])
            if ng in source_ngrams:
                cleaned_words.extend(ans_words[i : i + max_words])
                cleaned_words.append("[...]")
                i += window_len
                continue
        cleaned_words.append(ans_words[i])
        i += 1
    return " ".join(cleaned_words)


class SlidingWindowIPLimiter:
    """In-memory per-IP requests-per-minute sliding window limiter."""

    def __init__(self, rpm: int = 10, *, clock: Callable[[], float] | None = None) -> None:
        self.rpm = int(rpm)
        self._clock = clock or time.monotonic
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check_and_record(self, client_ip: str) -> tuple[bool, int]:
        """Return `(allowed, retry_after_seconds)` for `client_ip`."""
        if self.rpm <= 0:
            return True, 0
        now = self._clock()
        cutoff = now - 60.0
        with self._lock:
            q = self._hits[client_ip]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.rpm:
                wait = max(1, int(math.ceil(60.0 - (now - q[0]))))
                return False, wait
            q.append(now)
            return True, 0


class DailyQuestionCapLimiter:
    """Global daily question cap persisted on disk (resets at UTC midnight)."""

    def __init__(
        self,
        cap: int,
        state_path: Path,
        *,
        utc_now_fn: Callable[[], datetime.datetime] | None = None,
    ) -> None:
        self.cap = int(cap)
        self.state_path = state_path
        self._utc_now = utc_now_fn or (lambda: datetime.datetime.now(datetime.timezone.utc))
        self._lock = threading.Lock()

    def _seconds_until_reset(self, now: datetime.datetime) -> int:
        nxt = (now + datetime.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return max(1, int(math.ceil((nxt - now).total_seconds())))

    def _read_state(self, today: str) -> int:
        if not self.state_path.exists():
            return 0
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if data.get("date") == today:
                return int(data.get("count") or 0)
        except Exception:
            return 0
        return 0

    def _write_state(self, today: str, count: int) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"date": today, "count": count}), encoding="utf-8")
        tmp.replace(self.state_path)

    def check_and_increment(self) -> tuple[bool, int, int]:
        """Return `(allowed, retry_after_s, remaining_after)`."""
        if self.cap <= 0:
            return True, 0, -1
        now = self._utc_now()
        today = now.date().isoformat()
        with self._lock:
            count = self._read_state(today)
            if count >= self.cap:
                return False, self._seconds_until_reset(now), 0
            count += 1
            self._write_state(today, count)
            return True, 0, max(0, self.cap - count)

    def get_status(self) -> dict[str, int | str]:
        """Return today's count and remaining cap without mutating."""
        now = self._utc_now()
        today = now.date().isoformat()
        with self._lock:
            count = self._read_state(today)
        return {
            "date": today,
            "used": count,
            "cap": self.cap,
            "remaining": max(0, self.cap - count) if self.cap > 0 else -1,
        }


class AskRequest(BaseModel):
    """Request payload for `/api/ask` and `/api/ask/sync`."""

    question: str = Field(..., min_length=1)

    @field_validator("question")
    @classmethod
    def _strip_question(cls, val: str) -> str:
        cleaned = (val or "").strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned


class AskResponse(BaseModel):
    """Synchronous / final answer payload returned to frontend clients."""

    question: str
    answer: str
    citations: list[dict[str, Any]]
    source_type: str
    final_status: str
    confidence: str | None = None
    confidence_reasons: list[str] = Field(default_factory=list)
    guard_risk: str = "LOW"
    hardened_mode: bool = False
    retry_count: int = 0
    latency_s: float = 0.0
    trace: list[dict[str, Any]] = Field(default_factory=list)


def resolve_client_ip(request: Request, settings: Settings) -> str:
    """Resolve client IP respecting `TRUST_PROXY`."""
    if settings.TRUST_PROXY:
        fwd = request.headers.get("x-forwarded-for", "")
        if fwd.strip():
            return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _format_final_payload(question: str, state: dict[str, Any], settings: Settings) -> dict[str, Any]:
    """Convert raw graph final state into API response schema with snippet truncation."""
    answer = str(state.get("answer") or "")
    sources = list(state.get("retrieved_chunks") or []) + list(state.get("web_results") or [])
    if settings.KNOWLEDGE_BASE == "open":
        answer = _cap_verbatim_overlap_in_answer(answer, sources, max_words=min(25, settings.SNIPPET_MAX_WORDS))

    citations = [sanitize_citation(c, settings) for c in (state.get("citations") or [])]
    return {
        "question": question,
        "answer": answer,
        "citations": citations,
        "source_type": str(state.get("source_type") or "none"),
        "final_status": str(state.get("final_status") or "refused"),
        "confidence": state.get("confidence"),
        "confidence_reasons": list(state.get("confidence_reasons") or []),
        "guard_risk": str(state.get("guard_risk") or "LOW"),
        "hardened_mode": bool(state.get("hardened_mode", False)),
        "retry_count": int(state.get("retry_count") or 0),
        "latency_s": float(state.get("latency_s") or 0.0),
        "trace": list(state.get("trace") or []),
    }


def _sse_frame(event: str, data: dict[str, Any]) -> str:
    """Format one Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    *,
    settings: Settings | None = None,
    run_fn: Callable[..., dict[str, Any]] | None = None,
    stream_fn: Callable[..., Any] | None = None,
    pinecone_probe_fn: Callable[[Settings], dict[str, Any]] | None = None,
    ip_clock: Callable[[], float] | None = None,
    utc_now_fn: Callable[[], datetime.datetime] | None = None,
) -> FastAPI:
    """Build configured FastAPI instance with injectable dependencies for clean testing."""
    cfg = settings or get_settings()
    runner = run_fn or run_agent_v2
    streamer = stream_fn or stream_agent_v2

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        flush_observability()

    app = FastAPI(title="VeriRAG API", version="0.1.0", lifespan=lifespan)

    origins = [o.strip() for o in (cfg.CORS_ORIGINS or "").split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["http://localhost:5173"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
        expose_headers=["Retry-After", "X-Request-ID"],
    )

    ip_limiter = SlidingWindowIPLimiter(rpm=cfg.API_RATE_LIMIT_RPM, clock=ip_clock)
    daily_cap = DailyQuestionCapLimiter(
        cap=cfg.DEMO_DAILY_QUESTION_CAP,
        state_path=cfg.CACHE_DIR / "demo_daily_cap.json",
        utc_now_fn=utc_now_fn,
    )
    concurrency_sem = anyio.Semaphore(max(1, int(cfg.API_MAX_CONCURRENT_REQUESTS)))
    health_cache: dict[str, Any] = {"ts": -999.0, "payload": None}

    @app.middleware("http")
    async def security_and_privacy_logging(request: Request, call_next: Any) -> Response:
        req_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        response = await call_next(request)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
        logger.info(
            "request_id=%s method=%s path=%s status=%s latency_ms=%.2f",
            req_id,
            request.method,
            request.url.path,
            response.status_code,
            latency_ms,
        )
        return response

    def _default_pinecone_probe(active_cfg: Settings) -> dict[str, Any]:
        if active_cfg.LLM_STUB:
            return {"status": "stubbed", "vectors": 0}
        if not active_cfg.PINECONE_API_KEY or not active_cfg.PINECONE_INDEX:
            return {"status": "unconfigured"}
        try:
            from pinecone import Pinecone

            pc = Pinecone(api_key=active_cfg.PINECONE_API_KEY)
            idx = pc.Index(active_cfg.PINECONE_INDEX)
            stats = idx.describe_index_stats()
            ns, _, _ = resolve_namespace_and_bm25(settings=active_cfg)
            ns_map = stats.get("namespaces", {}) if isinstance(stats, dict) else getattr(stats, "namespaces", {}) or {}
            ns_info = ns_map.get(ns)
            count = ns_info.get("vector_count", 0) if isinstance(ns_info, dict) else getattr(ns_info, "vector_count", 0)
            return {"status": "ok", "namespace": ns, "vector_count": int(count or 0)}
        except Exception as exc:
            return {"status": "degraded", "error": exc.__class__.__name__}

    probe_fn = pinecone_probe_fn or _default_pinecone_probe

    def _enforce_limits_and_validate(request: Request, body: AskRequest) -> str:
        if len(body.question) > int(cfg.API_MAX_INPUT_CHARS):
            raise HTTPException(
                status_code=422,
                detail=f"Question exceeds maximum length of {cfg.API_MAX_INPUT_CHARS} characters.",
            )
        client_ip = resolve_client_ip(request, cfg)
        allowed_ip, retry_ip = ip_limiter.check_and_record(client_ip)
        if not allowed_ip:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait before asking another question.",
                headers={"Retry-After": str(retry_ip)},
            )
        allowed_day, retry_day, _ = daily_cap.check_and_increment()
        if not allowed_day:
            raise HTTPException(
                status_code=503,
                detail="Daily demo question capacity reached. Try again after UTC midnight or view recorded examples.",
                headers={"Retry-After": str(retry_day)},
            )
        q_hash = hashlib.sha256(body.question.encode("utf-8")).hexdigest()[:8]
        logger.info("ask_accepted q_hash=%s q_len=%d", q_hash, len(body.question))
        return q_hash

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        now = time.monotonic()
        if health_cache["payload"] is not None and (now - float(health_cache["ts"])) < 60.0:
            return dict(health_cache["payload"])

        ns, chunks_path, bm25_path = resolve_namespace_and_bm25(settings=cfg)
        pc_status = probe_fn(cfg)
        payload = {
            "status": "ok" if pc_status.get("status") in ("ok", "stubbed", "unconfigured") else "degraded",
            "knowledge_base": cfg.KNOWLEDGE_BASE,
            "namespace": ns,
            "bm25_ready": bm25_path.exists(),
            "chunks_ready": chunks_path.exists(),
            "pinecone": pc_status,
            "daily_cap": daily_cap.get_status(),
            "stub_mode": is_stub_mode(cfg),
        }
        health_cache["ts"] = now
        health_cache["payload"] = payload
        return payload

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        ns, _, _ = resolve_namespace_and_bm25(settings=cfg)
        examples_ok = cfg.EXAMPLES_PATH.exists()
        return {
            "knowledge_base": cfg.KNOWLEDGE_BASE,
            "namespace": ns,
            "retrieval_mode": cfg.RETRIEVAL_MODE,
            "max_input_chars": cfg.API_MAX_INPUT_CHARS,
            "snippet_max_words": min(25, cfg.SNIPPET_MAX_WORDS) if cfg.KNOWLEDGE_BASE == "open" else cfg.SNIPPET_MAX_WORDS,
            "rate_limit_rpm": cfg.API_RATE_LIMIT_RPM,
            "daily_question_cap": cfg.DEMO_DAILY_QUESTION_CAP,
            "models": get_role_models_map(cfg),
            "examples_available": examples_ok,
            "stub_mode": is_stub_mode(cfg),
        }

    @app.get("/api/examples")
    def examples() -> dict[str, Any]:
        if not cfg.EXAMPLES_PATH.exists():
            return {"examples": [], "knowledge_base": cfg.KNOWLEDGE_BASE}
        raw = json.loads(cfg.EXAMPLES_PATH.read_text(encoding="utf-8"))
        ex_list = []
        for item in raw.get("examples") or []:
            sanitized = dict(item)
            if "citations" in sanitized and isinstance(sanitized["citations"], list):
                sanitized["citations"] = [sanitize_citation(c, cfg) for c in sanitized["citations"]]
            ex_list.append(sanitized)
        return {
            "generated_at": raw.get("generated_at"),
            "knowledge_base": raw.get("knowledge_base", cfg.KNOWLEDGE_BASE),
            "examples": ex_list,
        }

    @app.post("/api/ask/sync", response_model=AskResponse)
    async def ask_sync(request: Request, body: AskRequest) -> JSONResponse | dict[str, Any]:
        q_hash = _enforce_limits_and_validate(request, body)
        try:
            async with concurrency_sem:
                with observe_span(
                    "api.ask.sync",
                    metadata={"question_hash": q_hash, "kb": cfg.KNOWLEDGE_BASE},
                    settings=cfg,
                ):
                    state = await anyio.to_thread.run_sync(lambda: runner(body.question, settings=cfg))
        except QuotaExhausted as exc:
            wait_s = max(1, int(math.ceil(exc.wait_seconds or 3600)))
            return JSONResponse(
                status_code=503,
                content={
                    "detail": f"Upstream model quota exhausted ({exc.model}); resets at {exc.resets_at}.",
                    "resets_at": exc.resets_at,
                },
                headers={"Retry-After": str(wait_s)},
            )
        return _format_final_payload(body.question, state, cfg)

    @app.post("/api/ask")
    async def ask_stream(request: Request, body: AskRequest) -> StreamingResponse:
        _enforce_limits_and_validate(request, body)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

        def _worker() -> None:
            merged_state: dict[str, Any] = {
                "question": body.question,
                "trace": [],
                "citations": [],
                "retrieved_chunks": [],
                "web_results": [],
            }
            seen_trace_len = 0
            t0 = time.perf_counter()
            try:
                for update in streamer(body.question, settings=cfg):
                    if isinstance(update, dict):
                        for _node, patch in update.items():
                            if isinstance(patch, dict):
                                merged_state.update(patch)
                                trace_list = list(merged_state.get("trace") or [])
                                while seen_trace_len < len(trace_list):
                                    ev = trace_list[seen_trace_len]
                                    seen_trace_len += 1
                                    loop.call_soon_threadsafe(queue.put_nowait, ("trace", dict(ev)))
                merged_state.setdefault("latency_s", round(time.perf_counter() - t0, 4))
                payload = _format_final_payload(body.question, merged_state, cfg)
                loop.call_soon_threadsafe(queue.put_nowait, ("answer", payload))
            except QuotaExhausted as exc:
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    (
                        "error",
                        {
                            "status": 503,
                            "detail": f"Model quota exhausted ({exc.model}); resets at {exc.resets_at}.",
                            "resets_at": exc.resets_at,
                        },
                    ),
                )
            except Exception as exc:
                logger.exception("SSE worker failure")
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    ("error", {"status": 500, "detail": f"Internal error: {exc.__class__.__name__}"}),
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, ("done", {}))
                loop.call_soon_threadsafe(queue.put_nowait, None)

        async def _event_gen() -> AsyncIterator[str]:
            async with concurrency_sem:
                fut = loop.run_in_executor(None, _worker)
                try:
                    while True:
                        if await request.is_disconnected():
                            break
                        item = await queue.get()
                        if item is None:
                            break
                        ev_name, ev_data = item
                        yield _sse_frame(ev_name, ev_data)
                finally:
                    if not fut.done():
                        await asyncio.wrap_future(fut)

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()
