"""Modular LangGraph nodes for VeriRAG's self-correcting RAG pipeline."""

from __future__ import annotations

import datetime
import json
import logging
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.app.baseline import format_page_range
from backend.app.config import Settings, get_role_model, get_settings
from backend.app.graph.prompts import (
    DEFAULT_TEXTBOOK_KB_DESC,
    DIRECT_SYSTEM_PROMPT,
    GENERATE_SYSTEM_PROMPT,
    GRADER_SYSTEM_PROMPT,
    REWRITE_SYSTEM_PROMPT,
    ROUTER_SYSTEM_PROMPT,
)
from backend.app.graph.state import AgentState, TraceEvent
from backend.app.llm import QuotaExhausted, canonical_model_name, complete_structured, complete_text
from backend.app.retrieval.retrieve import retrieve
from backend.app.retrieval.web_search import search_web

logger = logging.getLogger(__name__)


class RouterOutput(BaseModel):
    """Structured routing decision."""

    route: Literal["direct", "documents", "web"]
    reason: str


class GraderOutput(BaseModel):
    """Structured evidence sufficiency judgment."""

    sufficient: bool
    reason: str
    useful_chunks: list[int] = Field(default_factory=list)
    false_premise: bool = False


class GenerateOutput(BaseModel):
    """Structured grounded answer with explicit context citation numbers."""

    answer: str
    cited: list[int] = Field(default_factory=list)


def _accumulate_usage(
    state: AgentState,
    role: str,
    prompt_toks: int,
    comp_toks: int,
    reason_toks: int,
) -> dict[str, Any]:
    """Increment per-role call count and token totals."""
    calls = dict(state.get("calls_by_role") or {})
    calls[role] = int(calls.get(role, 0)) + 1
    return {
        "calls_by_role": calls,
        "prompt_tokens": int(state.get("prompt_tokens") or 0) + prompt_toks,
        "completion_tokens": int(state.get("completion_tokens") or 0) + comp_toks,
        "reasoning_tokens": int(state.get("reasoning_tokens") or 0) + reason_toks,
    }


def _append_trace(state: AgentState, event: TraceEvent) -> list[TraceEvent]:
    """Return a new trace list with `event` appended."""
    return list(state.get("trace") or []) + [event]


def _format_context_blocks(chunks: list[dict[str, Any]]) -> str:
    """Render document or web chunks into numbered blocks `[1]..[n]`."""
    if not chunks:
        return "(No context available.)"
    blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        if ch.get("source_type") == "web" or ch.get("url"):
            header = f"[{idx}] Web: {ch.get('title', '')} ({ch.get('url', '')})"
        else:
            chapter = ch.get("chapter") or "Unknown Chapter"
            p_start = int(ch.get("page_start") or ch.get("page_number") or 0)
            p_end = int(ch.get("page_end") or p_start)
            header = f"[{idx}] Chapter: {chapter} ({format_page_range(p_start, p_end)})"
        blocks.append(f"{header}\n{ch.get('text', '')}")
    return "\n\n---\n\n".join(blocks)


def _build_citations_from_indices(
    cited_indices: list[int],
    chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert 1-indexed `cited_indices` into deduplicated citation metadata dicts."""
    citations: list[dict[str, Any]] = []
    seen: set[int] = set()
    for raw_n in cited_indices:
        try:
            n = int(raw_n)
        except (TypeError, ValueError):
            continue
        if n in seen or n < 1 or n > len(chunks):
            continue
        seen.add(n)
        ch = chunks[n - 1]
        if ch.get("source_type") == "web" or ch.get("url"):
            citations.append(
                {
                    "n": n,
                    "source_type": "web",
                    "title": ch.get("title", ""),
                    "url": ch.get("url", ""),
                    "chunk_id": ch.get("chunk_id", ""),
                    "text": ch.get("text", ""),
                }
            )
        else:
            p_start = int(ch.get("page_start") or ch.get("page_number") or 0)
            p_end = int(ch.get("page_end") or p_start)
            citations.append(
                {
                    "n": n,
                    "source_type": "documents",
                    "file_name": ch.get("file_name", ""),
                    "chapter": ch.get("chapter", ""),
                    "page_start": p_start,
                    "page_end": p_end,
                    "chunk_id": ch.get("chunk_id", ""),
                    "text": ch.get("text", ""),
                    "math_heavy": bool(ch.get("math_heavy", False)),
                    "low_quality": bool(ch.get("low_quality", False)),
                }
            )
    return citations


def _log_grader_call(
    *,
    question: str,
    chunks: list[dict[str, Any]],
    decision: bool,
    reason: str,
    source_type: str,
    settings: Settings,
) -> None:
    """Append grader decision and chunk excerpts to `data/processed/grader_log.jsonl`."""
    log_path = settings.PROCESSED_DIR / "grader_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "question": question,
        "source_type": source_type,
        "sufficient": decision,
        "reason": reason,
        "chunks": [
            {
                "chunk_id": c.get("chunk_id", ""),
                "page_start": c.get("page_start", 0),
                "page_end": c.get("page_end", 0),
                "text": c.get("text", ""),
            }
            for c in chunks
        ],
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def guardrail_node(state: AgentState) -> dict[str, Any]:
    """Pass-through guardrail node (Phase 6 adds active injection/output checks)."""
    t0 = time.perf_counter()
    return {
        "current_query": state.get("current_query") or state["question"],
        "retry_count": int(state.get("retry_count") or 0),
        "trace": _append_trace(
            state,
            {
                "node": "guardrail",
                "decision": "pass",
                "detail": "Pass-through check passed",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "tokens": 0,
                "model": "none",
            },
        ),
    }


def router_node(
    state: AgentState,
    *,
    settings: Settings | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Route question to `'direct'`, `'documents'`, or `'web'`; default `'documents'` on error."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    model_canon = canonical_model_name(get_role_model("router", cfg))
    kb_desc = cfg.KB_DESCRIPTION.strip() or DEFAULT_TEXTBOOK_KB_DESC
    sys_prompt = ROUTER_SYSTEM_PROMPT.format(kb_description=kb_desc)

    try:
        res = complete_structured(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Question: {state['question']}"},
            ],
            RouterOutput,
            role="router",
            temperature=0.0,
            use_cache=use_cache,
            settings=cfg,
        )
        route = res.parsed.route
        reason = res.parsed.reason
        p_tok, c_tok, r_tok = res.prompt_tokens, res.completion_tokens, res.reasoning_tokens
        model_used = res.model
    except QuotaExhausted:
        raise
    except Exception as exc:
        logger.warning("Router failed (%s: %s); defaulting to 'documents'.", type(exc).__name__, exc)
        route = "documents"
        reason = f"Router parse/call fallback to documents ({type(exc).__name__})."
        p_tok = c_tok = r_tok = 0
        model_used = model_canon

    usage = _accumulate_usage(state, "router", p_tok, c_tok, r_tok)
    return {
        "route": route,
        **usage,
        "trace": _append_trace(
            state,
            {
                "node": "router",
                "decision": route,
                "detail": reason[:140],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "tokens": p_tok + c_tok,
                "model": model_used,
            },
        ),
    }


def retrieve_node(
    state: AgentState,
    *,
    settings: Settings | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Retrieve document chunks using `RETRIEVAL_MODE` for `current_query`."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    query = state.get("current_query") or state["question"]
    chunks, info = retrieve(query, mode=cfg.RETRIEVAL_MODE, use_cache=use_cache, settings=cfg)
    return {
        "retrieved_chunks": chunks,
        "source_type": "documents",
        "retrieval_info": info,
        "trace": _append_trace(
            state,
            {
                "node": "retrieve",
                "decision": str(info.get("mode", cfg.RETRIEVAL_MODE)),
                "detail": (
                    f"chunks={len(chunks)}, cands={info.get('candidates_considered', 0)}, "
                    f"reranked={info.get('reranked', False)}"
                ),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "tokens": 0,
                "model": cfg.EMBEDDING_MODEL,
            },
        ),
    }


def grade_node(
    state: AgentState,
    *,
    settings: Settings | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Grade active context (`web_results` or `retrieved_chunks`) for sufficiency."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    src_type = state.get("source_type") or "documents"
    active_chunks = list(
        state.get("web_results") if src_type == "web" else state.get("retrieved_chunks") or []
    )
    model_canon = canonical_model_name(get_role_model("grader", cfg))

    if not active_chunks:
        grade_dict = {
            "sufficient": False,
            "reason": f"No {src_type} passages retrieved.",
            "useful_chunks": [],
            "false_premise": False,
        }
        _log_grader_call(
            question=state["question"],
            chunks=[],
            decision=False,
            reason=grade_dict["reason"],
            source_type=src_type,
            settings=cfg,
        )
        return {
            "grade": grade_dict,
            "trace": _append_trace(
                state,
                {
                    "node": "grade",
                    "decision": "insufficient",
                    "detail": grade_dict["reason"],
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "tokens": 0,
                    "model": model_canon,
                },
            ),
        }

    ctx_str = _format_context_blocks(active_chunks)
    res = complete_structured(
        [
            {"role": "system", "content": GRADER_SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {state['question']}\n\nPassages:\n{ctx_str}"},
        ],
        GraderOutput,
        role="grader",
        temperature=0.0,
        use_cache=use_cache,
        settings=cfg,
    )
    parsed = res.parsed
    valid_indices = [
        i for i in parsed.useful_chunks if isinstance(i, int) and 1 <= i <= len(active_chunks)
    ]
    kept_chunks = (
        [active_chunks[i - 1] for i in valid_indices]
        if ((parsed.sufficient or parsed.false_premise) and valid_indices)
        else active_chunks
    )
    grade_dict = {
        "sufficient": bool(parsed.sufficient),
        "reason": parsed.reason,
        "useful_chunks": valid_indices if valid_indices else list(range(1, len(kept_chunks) + 1)),
        "false_premise": bool(parsed.false_premise),
    }

    _log_grader_call(
        question=state["question"],
        chunks=active_chunks,
        decision=bool(parsed.sufficient),
        reason=parsed.reason,
        source_type=src_type,
        settings=cfg,
    )

    usage = _accumulate_usage(
        state, "grader", res.prompt_tokens, res.completion_tokens, res.reasoning_tokens
    )
    out: dict[str, Any] = {
        "grade": grade_dict,
        **usage,
        "trace": _append_trace(
            state,
            {
                "node": "grade",
                "decision": f"sufficient={parsed.sufficient} (fp={parsed.false_premise})",
                "detail": parsed.reason[:140],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "tokens": res.prompt_tokens + res.completion_tokens,
                "model": res.model,
            },
        ),
    }
    if src_type == "web":
        out["web_results"] = kept_chunks
    else:
        out["retrieved_chunks"] = kept_chunks
    return out


def rewrite_node(
    state: AgentState,
    *,
    settings: Settings | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Rewrite `current_query` for better textbook retrieval and increment `retry_count`."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    prev_query = state.get("current_query") or state["question"]
    grade_reason = (state.get("grade") or {}).get("reason", "Insufficient evidence.")
    new_retry = int(state.get("retry_count") or 0) + 1

    res = complete_text(
        [
            {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Original question: {state['question']}\n"
                    f"Previous query: {prev_query}\n"
                    f"Grader feedback: {grade_reason}\n"
                    "Rewritten search query:"
                ),
            },
        ],
        role="rewrite",
        temperature=0.0,
        use_cache=use_cache,
        settings=cfg,
    )
    rewritten = res.content.strip().strip('"') or prev_query
    usage = _accumulate_usage(
        state, "rewrite", res.prompt_tokens, res.completion_tokens, res.reasoning_tokens
    )
    return {
        "current_query": rewritten,
        "retry_count": new_retry,
        **usage,
        "trace": _append_trace(
            state,
            {
                "node": "rewrite",
                "decision": f"retry={new_retry}",
                "detail": rewritten[:140],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "tokens": res.prompt_tokens + res.completion_tokens,
                "model": res.model,
            },
        ),
    }


def web_search_node(
    state: AgentState,
    *,
    settings: Settings | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Search the web with Tavily on the original question (max 5 results)."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    results, cache_hit = search_web(
        state["question"],
        max_results=5,
        use_cache=use_cache,
        settings=cfg,
    )
    return {
        "web_results": results,
        "source_type": "web",
        "web_used": True,
        "trace": _append_trace(
            state,
            {
                "node": "web_search",
                "decision": f"hits={len(results)}",
                "detail": f"tavily cache_hit={cache_hit}",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "tokens": 0,
                "model": "tavily",
            },
        ),
    }


def generate_node(
    state: AgentState,
    *,
    settings: Settings | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Generate a grounded answer with `[n]` citations from `cited` indices."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    src_type = state.get("source_type") or "documents"
    chunks = list(
        state.get("web_results") if src_type == "web" else state.get("retrieved_chunks") or []
    )
    grade_info = state.get("grade") or {}
    fp_flag = bool(grade_info.get("false_premise", False))
    ctx_str = _format_context_blocks(chunks)

    user_msg = (
        f"Question: {state['question']}\n"
        f"False premise flagged: {fp_flag}\n\n"
        f"Selected Context:\n{ctx_str}"
    )
    res = complete_structured(
        [
            {"role": "system", "content": GENERATE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        GenerateOutput,
        role="generator",
        temperature=0.0,
        use_cache=use_cache,
        settings=cfg,
    )
    citations = _build_citations_from_indices(res.parsed.cited, chunks)
    final_status = "answered_web" if src_type == "web" else "answered_docs"

    usage = _accumulate_usage(
        state, "generator", res.prompt_tokens, res.completion_tokens, res.reasoning_tokens
    )
    return {
        "answer": res.parsed.answer,
        "citations": citations,
        "source_type": src_type,
        "final_status": final_status,
        **usage,
        "trace": _append_trace(
            state,
            {
                "node": "generate",
                "decision": final_status,
                "detail": f"cited={len(citations)}, false_premise={fp_flag}",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "tokens": res.prompt_tokens + res.completion_tokens,
                "model": res.model,
            },
        ),
    }


def direct_answer_node(
    state: AgentState,
    *,
    settings: Settings | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Answer simple conversational/general queries directly without retrieval."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    res = complete_text(
        [
            {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {state['question']}"},
        ],
        role="generator",
        temperature=0.0,
        use_cache=use_cache,
        settings=cfg,
    )
    usage = _accumulate_usage(
        state, "generator", res.prompt_tokens, res.completion_tokens, res.reasoning_tokens
    )
    return {
        "answer": res.content,
        "citations": [],
        "source_type": "direct",
        "final_status": "answered_direct",
        **usage,
        "trace": _append_trace(
            state,
            {
                "node": "direct_answer",
                "decision": "answered_direct",
                "detail": "Direct response without retrieval",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "tokens": res.prompt_tokens + res.completion_tokens,
                "model": res.model,
            },
        ),
    }


def fallback_refuse_node(state: AgentState) -> dict[str, Any]:
    """Refuse safely when neither documents nor web contain reliable supporting evidence."""
    t0 = time.perf_counter()
    retries = int(state.get("retry_count") or 0)
    web_used = bool(state.get("web_used"))
    grade_reason = (state.get("grade") or {}).get("reason", "")

    tried_parts = [f"textbook hybrid search (retries={retries})"]
    if web_used:
        tried_parts.append("Tavily web search")
    tried_str = " and ".join(tried_parts)

    msg = (
        f"I cannot answer this reliably because sufficient supporting evidence was not found "
        f"after searching {tried_str}."
    )
    if grade_reason:
        msg += f" Reason: {grade_reason}"

    return {
        "answer": msg,
        "citations": [],
        "source_type": "none",
        "final_status": "refused",
        "trace": _append_trace(
            state,
            {
                "node": "fallback_refuse",
                "decision": "refused",
                "detail": f"tried: {tried_str}",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "tokens": 0,
                "model": "none",
            },
        ),
    }
