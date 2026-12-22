"""LangGraph builder and runners for Phase 6 (`agentic_v2` and ablation variants)."""

from __future__ import annotations

import time
from typing import Any, Iterator

from langgraph.graph import END, START, StateGraph

from backend.app.config import Settings, get_settings
from backend.app.graph.builder import _initial_state
from backend.app.graph.nodes import (
    fallback_refuse_node,
    retrieve_node,
    rewrite_node,
    web_search_node,
)
from backend.app.graph.nodes_v2 import (
    direct_answer_v2_node,
    faithfulness_node,
    generate_v2_node,
    grade_v2_node,
    guardrail_v2_node,
    router_v2_node,
    sanitize_and_confidence_node,
)
from backend.app.graph.state import AgentState


def build_agent_v2_graph(
    *,
    guard_enabled: bool | None = None,
    sanitize_output_enabled: bool | None = None,
    faithfulness_enabled: bool | None = None,
    confidence_enabled: bool | None = None,
    enable_rewrite: bool | None = None,
    enable_web: bool | None = None,
    enable_router: bool = True,
    grader_backend: str | None = None,
    distilled_scorer_fn: Any | None = None,
    use_cache: bool = True,
    settings: Settings | None = None,
):
    """Compile `agentic_v2` graph; with all 4 v2 flags False, matches frozen `agentic`."""
    cfg = settings or get_settings()
    do_guard = cfg.GUARD_ENABLED if guard_enabled is None else bool(guard_enabled)
    do_sanitize = cfg.SANITIZE_OUTPUT if sanitize_output_enabled is None else bool(sanitize_output_enabled)
    do_faith = cfg.FAITHFULNESS_ENABLED if faithfulness_enabled is None else bool(faithfulness_enabled)
    do_conf = cfg.CONFIDENCE_ENABLED if confidence_enabled is None else bool(confidence_enabled)
    do_rewrite = cfg.ENABLE_REWRITE if enable_rewrite is None else bool(enable_rewrite)
    do_web = cfg.ENABLE_WEB if enable_web is None else bool(enable_web)
    max_retries = int(cfg.MAX_RETRIES)

    v2_prompts_active = any((do_guard, do_sanitize, do_faith, do_conf))

    graph = StateGraph(AgentState)
    graph.add_node("guardrail", lambda s: guardrail_v2_node(s, guard_enabled=do_guard, settings=cfg))
    if enable_router:
        graph.add_node(
            "router",
            lambda s: router_v2_node(s, v2_prompts_active=v2_prompts_active, settings=cfg, use_cache=use_cache),
        )
    graph.add_node("retrieve", lambda s: retrieve_node(s, settings=cfg, use_cache=use_cache))
    graph.add_node(
        "grade",
        lambda s: grade_v2_node(
            s,
            v2_prompts_active=v2_prompts_active,
            grader_backend=grader_backend,
            distilled_scorer_fn=distilled_scorer_fn,
            settings=cfg,
            use_cache=use_cache,
        ),
    )
    graph.add_node("rewrite", lambda s: rewrite_node(s, settings=cfg, use_cache=use_cache))
    graph.add_node("web_search", lambda s: web_search_node(s, settings=cfg, use_cache=use_cache))
    graph.add_node(
        "generate",
        lambda s: generate_v2_node(s, v2_prompts_active=v2_prompts_active, settings=cfg, use_cache=use_cache),
    )
    graph.add_node(
        "direct_answer",
        lambda s: direct_answer_v2_node(s, v2_prompts_active=v2_prompts_active, settings=cfg, use_cache=use_cache),
    )
    graph.add_node("fallback_refuse", fallback_refuse_node)
    graph.add_node(
        "faithfulness",
        lambda s: faithfulness_node(s, faithfulness_enabled=do_faith, settings=cfg, use_cache=use_cache),
    )
    graph.add_node(
        "postprocess",
        lambda s: sanitize_and_confidence_node(
            s, sanitize_enabled=do_sanitize, confidence_enabled=do_conf
        ),
    )

    def _after_guard(state: AgentState) -> str:
        if state.get("guard_blocked"):
            return "postprocess"
        return "router" if enable_router else "retrieve"

    def _after_router(state: AgentState) -> str:
        route = state.get("route", "documents")
        if route == "direct":
            return "direct_answer"
        if route == "web":
            return "web_search" if (do_web and not state.get("hardened_mode")) else "retrieve"
        return "retrieve"

    def _after_grade(state: AgentState) -> str:
        grade = state.get("grade") or {}
        sufficient = bool(grade.get("sufficient", False))
        false_premise = bool(grade.get("false_premise", False))
        src_type = state.get("source_type", "documents")
        retries = int(state.get("retry_count") or 0)
        web_allowed = do_web and not bool(state.get("hardened_mode"))

        if sufficient or false_premise:
            return "generate"
        if src_type == "web":
            return "fallback_refuse"
        if do_rewrite and retries < max_retries:
            return "rewrite"
        if web_allowed:
            return "web_search"
        return "fallback_refuse"

    graph.add_edge(START, "guardrail")
    graph.add_conditional_edges(
        "guardrail",
        _after_guard,
        {"postprocess": "postprocess", "router": "router", "retrieve": "retrieve"},
    )
    if enable_router:
        graph.add_conditional_edges(
            "router",
            _after_router,
            {"direct_answer": "direct_answer", "retrieve": "retrieve", "web_search": "web_search"},
        )
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        _after_grade,
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "web_search": "web_search",
            "fallback_refuse": "fallback_refuse",
        },
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("web_search", "grade")
    graph.add_edge("generate", "faithfulness")
    graph.add_edge("faithfulness", "postprocess")
    graph.add_edge("direct_answer", "postprocess")
    graph.add_edge("fallback_refuse", "postprocess")
    graph.add_edge("postprocess", END)

    return graph.compile()


def stream_agent_v2(
    question: str,
    *,
    guard_enabled: bool | None = None,
    sanitize_output_enabled: bool | None = None,
    faithfulness_enabled: bool | None = None,
    confidence_enabled: bool | None = None,
    use_cache: bool = True,
    settings: Settings | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream per-node state updates for `agentic_v2` via `graph.stream()`."""
    app = build_agent_v2_graph(
        guard_enabled=guard_enabled,
        sanitize_output_enabled=sanitize_output_enabled,
        faithfulness_enabled=faithfulness_enabled,
        confidence_enabled=confidence_enabled,
        use_cache=use_cache,
        settings=settings,
    )
    yield from app.stream(_initial_state(question), stream_mode="updates")


def run_agent_v2(
    question: str,
    *,
    guard_enabled: bool | None = None,
    sanitize_output_enabled: bool | None = None,
    faithfulness_enabled: bool | None = None,
    confidence_enabled: bool | None = None,
    enable_rewrite: bool | None = None,
    enable_web: bool | None = None,
    enable_router: bool = True,
    grader_backend: str | None = None,
    distilled_scorer_fn: Any | None = None,
    use_cache: bool = True,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run `agentic_v2` (or ablation / `agentic_distilled`) and return final state dict."""
    t0 = time.perf_counter()
    app = build_agent_v2_graph(
        guard_enabled=guard_enabled,
        sanitize_output_enabled=sanitize_output_enabled,
        faithfulness_enabled=faithfulness_enabled,
        confidence_enabled=confidence_enabled,
        enable_rewrite=enable_rewrite,
        enable_web=enable_web,
        enable_router=enable_router,
        grader_backend=grader_backend,
        distilled_scorer_fn=distilled_scorer_fn,
        use_cache=use_cache,
        settings=settings,
    )
    final_state: dict[str, Any] = dict(app.invoke(_initial_state(question)))
    final_state["latency_s"] = round(time.perf_counter() - t0, 4)
    return final_state
