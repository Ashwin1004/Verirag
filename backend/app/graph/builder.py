"""LangGraph builder and runners (`agentic` and `graded` ablation variants)."""

from __future__ import annotations

import time
from typing import Any, Iterator

from langgraph.graph import END, START, StateGraph

from backend.app.config import Settings, get_settings
from backend.app.graph.nodes import (
    direct_answer_node,
    fallback_refuse_node,
    generate_node,
    grade_node,
    guardrail_node,
    retrieve_node,
    rewrite_node,
    router_node,
    web_search_node,
)
from backend.app.graph.state import AgentState


def build_agent_graph(
    *,
    enable_rewrite: bool | None = None,
    enable_web: bool | None = None,
    enable_router: bool = True,
    use_cache: bool = True,
    settings: Settings | None = None,
):
    """Compile the VeriRAG LangGraph state machine (`graded` when router/rewrite/web off)."""
    cfg = settings or get_settings()
    do_rewrite = cfg.ENABLE_REWRITE if enable_rewrite is None else bool(enable_rewrite)
    do_web = cfg.ENABLE_WEB if enable_web is None else bool(enable_web)
    max_retries = int(cfg.MAX_RETRIES)

    graph = StateGraph(AgentState)

    graph.add_node("guardrail", guardrail_node)
    if enable_router:
        graph.add_node("router", lambda s: router_node(s, settings=cfg, use_cache=use_cache))
    graph.add_node("retrieve", lambda s: retrieve_node(s, settings=cfg, use_cache=use_cache))
    graph.add_node("grade", lambda s: grade_node(s, settings=cfg, use_cache=use_cache))
    graph.add_node("rewrite", lambda s: rewrite_node(s, settings=cfg, use_cache=use_cache))
    graph.add_node("web_search", lambda s: web_search_node(s, settings=cfg, use_cache=use_cache))
    graph.add_node("generate", lambda s: generate_node(s, settings=cfg, use_cache=use_cache))
    graph.add_node(
        "direct_answer", lambda s: direct_answer_node(s, settings=cfg, use_cache=use_cache)
    )
    graph.add_node("fallback_refuse", fallback_refuse_node)

    def _route_after_router(state: AgentState) -> str:
        route = state.get("route", "documents")
        if route == "direct":
            return "direct_answer"
        if route == "web":
            return "web_search" if do_web else "fallback_refuse"
        return "retrieve"

    def _route_after_grade(state: AgentState) -> str:
        grade = state.get("grade") or {}
        sufficient = bool(grade.get("sufficient", False))
        false_premise = bool(grade.get("false_premise", False))
        src_type = state.get("source_type", "documents")
        retries = int(state.get("retry_count") or 0)

        if sufficient or false_premise:
            return "generate"
        if src_type == "web":
            return "fallback_refuse"
        if do_rewrite and retries < max_retries:
            return "rewrite"
        if do_web:
            return "web_search"
        return "fallback_refuse"

    if enable_router:
        graph.add_edge(START, "guardrail")
        graph.add_edge("guardrail", "router")
        graph.add_conditional_edges(
            "router",
            _route_after_router,
            {
                "direct_answer": "direct_answer",
                "retrieve": "retrieve",
                "web_search": "web_search",
                "fallback_refuse": "fallback_refuse",
            },
        )
    else:
        graph.add_edge(START, "guardrail")
        graph.add_edge("guardrail", "retrieve")

    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        _route_after_grade,
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "web_search": "web_search",
            "fallback_refuse": "fallback_refuse",
        },
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("web_search", "grade")

    graph.add_edge("generate", END)
    graph.add_edge("direct_answer", END)
    graph.add_edge("fallback_refuse", END)

    return graph.compile()


def _initial_state(question: str, *, route_default: str = "documents") -> AgentState:
    """Create a fresh `AgentState` for `question`."""
    return {
        "question": question,
        "current_query": question,
        "route": route_default,
        "retrieved_chunks": [],
        "grade": {},
        "retry_count": 0,
        "web_results": [],
        "answer": "",
        "citations": [],
        "source_type": "none",
        "final_status": "refused",
        "trace": [],
        "calls_by_role": {},
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "cache_hit": False,
        "web_used": False,
        "retrieval_info": {},
    }


def stream_agent(
    question: str,
    *,
    variant: str = "agentic",
    use_cache: bool = True,
    settings: Settings | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream per-node state updates via `graph.stream()` for SSE or live CLI output."""
    if variant == "graded":
        app = build_agent_graph(
            enable_rewrite=False,
            enable_web=False,
            enable_router=False,
            use_cache=use_cache,
            settings=settings,
        )
    else:
        app = build_agent_graph(use_cache=use_cache, settings=settings)

    yield from app.stream(_initial_state(question), stream_mode="updates")


def run_agent(
    question: str,
    *,
    variant: str = "agentic",
    enable_rewrite: bool | None = None,
    enable_web: bool | None = None,
    enable_router: bool | None = None,
    use_cache: bool = True,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run the LangGraph agent (`agentic` or `graded`) and return final response dict."""
    t0 = time.perf_counter()
    if variant == "graded":
        app = build_agent_graph(
            enable_rewrite=False if enable_rewrite is None else enable_rewrite,
            enable_web=False if enable_web is None else enable_web,
            enable_router=False if enable_router is None else enable_router,
            use_cache=use_cache,
            settings=settings,
        )
    else:
        app = build_agent_graph(
            enable_rewrite=enable_rewrite,
            enable_web=enable_web,
            enable_router=True if enable_router is None else enable_router,
            use_cache=use_cache,
            settings=settings,
        )

    final_state: dict[str, Any] = dict(app.invoke(_initial_state(question)))
    final_state["latency_s"] = round(time.perf_counter() - t0, 4)
    return final_state
