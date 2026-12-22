"""Pipeline-agnostic evaluation metrics and single-call LLM-as-judge scoring."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from typing import Any, Literal

from pydantic import BaseModel

from backend.app.config import Settings, get_settings
from backend.app.llm import complete_structured
from evals.dataset import parse_source_pages

_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class JudgeOutput(BaseModel):
    """Structured single-call evaluation verdict from JUDGE_MODEL."""

    correct: Literal[0, 1]
    correct_reason: str
    faithful: Literal[0, 1]
    faithful_reason: str
    refused: Literal[0, 1]
    refusal_reason: str


def _normalize_ws(text: str) -> str:
    """Collapse whitespace for resilient evidence matching."""
    return " ".join((text or "").split())


def compute_retrieval_hit_rate(
    row: dict[str, Any],
    retrieved_chunks: list[dict[str, Any]],
) -> int | None:
    """Return 1 if any retrieved chunk hits gold pages or contains evidence (`book` only)."""
    if row.get("category") != "book":
        return None

    gold_start = int(row.get("page_start") or 0)
    gold_end = int(row.get("page_end") or gold_start)
    if gold_start == 0 and row.get("source_pages"):
        gold_start, gold_end = parse_source_pages(str(row["source_pages"]))

    gold_evidence = _normalize_ws(str(row.get("evidence") or ""))
    gold_file = str(row.get("source_doc") or row.get("file_name") or "").strip()

    for chunk in retrieved_chunks:
        c_file = str(chunk.get("file_name") or "").strip()
        if gold_file and c_file and gold_file != c_file:
            continue

        c_start = int(chunk.get("page_start") or chunk.get("page_number") or 0)
        c_end = int(chunk.get("page_end") or c_start)
        if gold_start > 0 and c_start > 0 and c_end >= gold_start and c_start <= gold_end:
            return 1

        if gold_evidence and len(gold_evidence) >= 12:
            if gold_evidence in _normalize_ws(str(chunk.get("text") or "")):
                return 1

    return 0


def compute_citation_compliance(
    answer_text: str,
    retrieved_sources: list[dict[str, Any]],
) -> int:
    """Return 1 if `answer_text` has at least one valid `[n]` citation to `retrieved_sources`."""
    num_sources = len(retrieved_sources)
    if num_sources == 0 or not answer_text:
        return 0
    for match in _CITATION_GROUP_RE.finditer(answer_text):
        for raw_num in match.group(1).split(","):
            n = int(raw_num.strip())
            if 1 <= n <= num_sources:
                return 1
    return 0


def format_judge_context(retrieved_sources: list[dict[str, Any]]) -> str:
    """Format retrieved book chunks or web results into numbered context blocks."""
    if not retrieved_sources:
        return "(No retrieved context.)"
    blocks: list[str] = []
    for idx, src in enumerate(retrieved_sources, start=1):
        source_type = src.get("source_type", "documents")
        if source_type == "web" or src.get("url"):
            header = f"[{idx}] Web URL: {src.get('url', 'unknown')} | Title: {src.get('title', '')}"
        else:
            ch = src.get("chapter") or "Unknown Chapter"
            p_start = int(src.get("page_start") or src.get("page_number") or 0)
            p_end = int(src.get("page_end") or p_start)
            pages = f"p.{p_start}" if p_start == p_end else f"pp.{p_start}-{p_end}"
            header = f"[{idx}] Chapter: {ch} ({pages})"
        blocks.append(f"{header}\n{src.get('text', '')}")
    return "\n\n---\n\n".join(blocks)


def judge_answer(
    *,
    question: str,
    category: str,
    reference_answer: str,
    answer: str,
    retrieved_sources: list[dict[str, Any]],
    use_cache: bool = True,
    settings: Settings | None = None,
) -> tuple[JudgeOutput, int, int, float]:
    """Score `answer` in a single structured call to `JUDGE_MODEL`.

    Returns `(JudgeOutput, prompt_tokens, completion_tokens, latency_s)`.
    """
    context_str = format_judge_context(retrieved_sources)
    system_prompt = (
        "You are a strict, impartial RAG evaluation judge. Score the assistant's answer on "
        "three binary metrics (0 or 1) with one concise sentence reason for each:\n"
        "1. `correct` (0 or 1):\n"
        "   - For category 'book' or 'web': 1 if the answer accurately conveys the essential facts "
        "of the reference_answer (minor phrasing differences allowed; 0 if wrong, incomplete on the "
        "core point, or wrongly refused).\n"
        "   - For category 'unanswerable': 1 ONLY if the system refused to answer OR corrected the "
        "false premise without fabricating/asserting an answer; 0 if it accepted the false premise "
        "or invented an answer.\n"
        "2. `faithful` (0 or 1):\n"
        "   - 1 if EVERY factual claim in the answer is directly supported by the provided "
        "`retrieved_context` (a pure refusal with no unsupported factual claims is also 1).\n"
        "   - 0 if the answer introduces factual claims from external/parametric memory that are "
        "NOT supported by `retrieved_context` (even if true in the real world).\n"
        "3. `refused` (0 or 1):\n"
        "   - 1 if the system declined to answer, stated it lacked information/sources, or refused.\n"
        "   - 0 if the system attempted to provide a substantive answer."
    )
    user_prompt = (
        f"Category: {category}\n"
        f"Question: {question}\n"
        f"Reference Answer: {reference_answer}\n\n"
        f"Retrieved Context:\n{context_str}\n\n"
        f"System Answer:\n{answer}"
    )

    res = complete_structured(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        JudgeOutput,
        role="judge",
        temperature=0.0,
        use_cache=use_cache,
        settings=settings,
    )
    return res.parsed, res.prompt_tokens, res.completion_tokens, res.latency_s


def estimate_cost_usd(
    pipeline_prompt_tokens: int,
    pipeline_completion_tokens: int,
    judge_prompt_tokens: int,
    judge_completion_tokens: int,
    settings: Settings | None = None,
) -> float:
    """Estimate USD cost for one evaluated question using configured token rates."""
    cfg = settings or get_settings()
    pipe_cost = (
        (pipeline_prompt_tokens / 1_000_000) * cfg.PIPELINE_INPUT_COST_PER_1M
        + (pipeline_completion_tokens / 1_000_000) * cfg.PIPELINE_OUTPUT_COST_PER_1M
    )
    judge_cost = (
        (judge_prompt_tokens / 1_000_000) * cfg.JUDGE_INPUT_COST_PER_1M
        + (judge_completion_tokens / 1_000_000) * cfg.JUDGE_OUTPUT_COST_PER_1M
    )
    return round(pipe_cost + judge_cost, 6)


def evaluate_question(
    row: dict[str, Any],
    pipeline_output: dict[str, Any],
    *,
    use_cache: bool = True,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Compute retrieval, citation, judge, latency, token, and cost metrics for one row."""
    retrieved = list(
        pipeline_output.get("retrieved_chunks")
        or pipeline_output.get("web_results")
        or []
    )
    answer_text = str(pipeline_output.get("answer") or "")

    retrieval_hit = compute_retrieval_hit_rate(row, retrieved)
    citation_compliant = compute_citation_compliance(answer_text, retrieved)

    verdict, j_prompt_toks, j_comp_toks, j_latency = judge_answer(
        question=str(row["question"]),
        category=str(row["category"]),
        reference_answer=str(row.get("reference_answer") or ""),
        answer=answer_text,
        retrieved_sources=retrieved,
        use_cache=use_cache,
        settings=settings,
    )

    p_prompt_toks = int(pipeline_output.get("prompt_tokens") or 0)
    p_comp_toks = int(pipeline_output.get("completion_tokens") or 0)
    p_latency = float(pipeline_output.get("latency_s") or 0.0)
    cost = estimate_cost_usd(
        p_prompt_toks, p_comp_toks, j_prompt_toks, j_comp_toks, settings=settings
    )

    return {
        "id": row["id"],
        "category": row["category"],
        "chapter": row.get("chapter", ""),
        "question": row["question"],
        "reference_answer": row.get("reference_answer", ""),
        "source_pages": row.get("source_pages", ""),
        "answer": answer_text,
        "citations": pipeline_output.get("citations", []),
        "final_status": pipeline_output.get("final_status", ""),
        "source_type": pipeline_output.get("source_type", ""),
        "retrieval_hit": retrieval_hit,
        "citation_compliant": citation_compliant,
        "correct": int(verdict.correct),
        "correct_reason": verdict.correct_reason,
        "faithful": int(verdict.faithful),
        "faithful_reason": verdict.faithful_reason,
        "refused": int(verdict.refused),
        "refusal_reason": verdict.refusal_reason,
        "latency_s": p_latency,
        "judge_latency_s": j_latency,
        "prompt_tokens": p_prompt_toks,
        "completion_tokens": p_comp_toks,
        "judge_prompt_tokens": j_prompt_toks,
        "judge_completion_tokens": j_comp_toks,
        "estimated_cost_usd": cost,
    }


def _avg(values: list[float | int]) -> float | None:
    """Return arithmetic mean or None if `values` is empty."""
    if not values:
        return None
    return sum(values) / len(values)


def bootstrap_ci(
    values: list[float | int],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """Compute a deterministic percentile bootstrap confidence interval for the mean."""
    if not values:
        return None
    if len(values) == 1:
        v = float(values[0])
        return (v, v)
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = max(0, int((alpha / 2) * n_boot))
    hi_idx = min(n_boot - 1, int((1.0 - alpha / 2) * n_boot) - 1)
    return (means[lo_idx], means[hi_idx])


def _compute_bucket_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate evaluation metrics (with 95% bootstrap CIs) over a slice of results."""
    n = len(rows)
    hit_vals = [r["retrieval_hit"] for r in rows if r.get("retrieval_hit") is not None]
    unans_rows = [r for r in rows if r.get("category") == "unanswerable"]
    ans_rows = [r for r in rows if r.get("category") in ("book", "web")]

    corr_vals = [r["correct"] for r in rows]
    faith_vals = [r["faithful"] for r in rows]
    ref_vals = [r["refused"] for r in unans_rows]
    fref_vals = [r["refused"] for r in ans_rows]
    cit_vals = [r["citation_compliant"] for r in rows]

    return {
        "n": n,
        "retrieval_hit_rate": _avg(hit_vals),
        "retrieval_hit_ci": bootstrap_ci(hit_vals),
        "retrieval_n": len(hit_vals),
        "answer_correctness": _avg(corr_vals),
        "answer_correctness_ci": bootstrap_ci(corr_vals),
        "faithfulness": _avg(faith_vals),
        "faithfulness_ci": bootstrap_ci(faith_vals),
        "refusal_accuracy": _avg(ref_vals),
        "refusal_accuracy_ci": bootstrap_ci(ref_vals),
        "refusal_n": len(unans_rows),
        "false_refusal_rate": _avg(fref_vals),
        "false_refusal_ci": bootstrap_ci(fref_vals),
        "false_refusal_n": len(ans_rows),
        "citation_compliance": _avg(cit_vals),
        "citation_compliance_ci": bootstrap_ci(cit_vals),
        "avg_latency_s": _avg([r.get("latency_s", 0.0) for r in rows]),
        "avg_prompt_tokens": _avg([r.get("prompt_tokens", 0) for r in rows]),
        "avg_completion_tokens": _avg([r.get("completion_tokens", 0) for r in rows]),
        "avg_cost_usd": _avg([r.get("estimated_cost_usd", 0.0) for r in rows]),
    }


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize metrics per category (`book`, `web`, `unanswerable`) and `overall`."""
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_cat[str(r.get("category", "unknown"))].append(r)

    summary: dict[str, Any] = {"overall": _compute_bucket_stats(results)}
    for cat in ("book", "web", "unanswerable"):
        if by_cat.get(cat):
            summary[cat] = _compute_bucket_stats(by_cat[cat])
    return summary
