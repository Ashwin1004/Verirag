"""LangGraph state definition for VeriRAG's self-correcting agent."""

from __future__ import annotations

from typing import Any, TypedDict


class TraceEvent(TypedDict, total=False):
    """Single execution trace event emitted by a graph node."""

    node: str
    decision: str
    detail: str
    latency_ms: float
    tokens: int
    model: str


class AgentState(TypedDict, total=False):
    """Shared state dictionary passed across all LangGraph agent nodes."""

    question: str
    current_query: str
    route: str
    retrieved_chunks: list[dict[str, Any]]
    grade: dict[str, Any]
    retry_count: int
    web_results: list[dict[str, Any]]
    answer: str
    citations: list[dict[str, Any]]
    source_type: str
    final_status: str
    trace: list[TraceEvent]
    calls_by_role: dict[str, int]
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cache_hit: bool
    web_used: bool
    retrieval_info: dict[str, Any]
    hardened_mode: bool
    guard_risk: str
    guard_blocked: bool
    faithfulness_passed: bool
    confidence: str
    confidence_reasons: list[str]
