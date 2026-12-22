"""Deterministic confidence indicator for `agentic_v2` (no LLM calls)."""

from __future__ import annotations

from typing import Any, Literal

ConfidenceLevel = Literal["high", "medium", "low"]


def compute_confidence(state: dict[str, Any]) -> tuple[ConfidenceLevel, list[str]]:
    """Compute `(level, reasons)` deterministically from execution trace and retrieval signals."""
    reasons: list[str] = []
    final_status = str(state.get("final_status") or "refused")
    source_type = str(state.get("source_type") or "none")
    retries = int(state.get("retry_count") or 0)
    citations = list(state.get("citations") or [])
    grade = dict(state.get("grade") or {})
    chunks = list(
        state.get("web_results") if source_type == "web" else state.get("retrieved_chunks") or []
    )
    best_rerank = max(
        (float(c.get("rerank_score", 0.0) or 0.0) for c in chunks),
        default=0.0,
    )
    faith_passed = state.get("faithfulness_passed")
    hardened = bool(state.get("hardened_mode", False))

    if final_status in ("refused", "blocked"):
        reasons.append(f"Final status is '{final_status}' (no grounded answer returned).")
        return "low", reasons

    if final_status == "answered_direct" or source_type == "direct":
        reasons.append("Answered directly without external/document verification.")
        return "medium", reasons

    score = 0
    if retries == 0 and bool(grade.get("sufficient", False)):
        score += 2
        reasons.append("Grader marked retrieved context sufficient on the first attempt.")
    elif retries > 0:
        reasons.append(f"Required {retries} query rewrite(s) before sufficiency.")

    if source_type == "documents":
        score += 1
        reasons.append("Grounded in primary textbook documents.")
    elif source_type == "web":
        reasons.append("Answered from web fallback rather than primary textbook.")

    if best_rerank >= 0.50:
        score += 1
        reasons.append(f"Strong best rerank score ({best_rerank:.2f}).")
    elif best_rerank > 0.0:
        reasons.append(f"Moderate/low rerank score ({best_rerank:.2f}).")

    if len(citations) >= 2:
        score += 1
        reasons.append(f"Supported by {len(citations)} citations.")
    elif len(citations) == 1:
        reasons.append("Supported by 1 citation.")
    else:
        score -= 2
        reasons.append("Answer carries 0 mapped citations.")

    if faith_passed is True:
        score += 1
        reasons.append("Passed claim-level faithfulness verification.")
    elif faith_passed is False:
        score -= 2
        reasons.append("Failed faithfulness check or required regeneration.")

    if hardened:
        score -= 1
        reasons.append("Executed in hardened mode (MEDIUM-risk input flag).")

    if score >= 4 and retries == 0 and not hardened and faith_passed is not False and len(citations) >= 1:
        return "high", reasons
    if score >= 1 and len(citations) >= 1:
        return "medium", reasons
    return "low", reasons
