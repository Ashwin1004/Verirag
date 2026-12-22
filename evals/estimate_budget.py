"""Estimate pipeline and judge LLM call budgets and multi-day pacing for evaluation."""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import Settings, get_settings  # noqa: E402
from backend.app.llm import canonical_model_name  # noqa: E402
from evals.dataset import DEFAULT_DATASET_JSONL, load_eval_dataset  # noqa: E402

console = Console()


def _variant_call_profile(variant: str, rows: list[dict[str, Any]], max_retries: int) -> dict[str, int]:
    """Return `(questions, pipeline_typical, pipeline_max, judge_calls)` for one variant."""
    n_total = len(rows)
    if variant == "closedbook":
        n_eval = sum(1 for r in rows if r.get("category") in ("book", "web"))
        return {
            "questions": n_eval,
            "pipeline_typical": n_eval,
            "pipeline_max": n_eval,
            "judge_calls": n_eval,
        }
    if variant in ("baseline", "hybrid"):
        return {
            "questions": n_total,
            "pipeline_typical": n_total,
            "pipeline_max": n_total,
            "judge_calls": n_total,
        }
    if variant == "graded":
        # retrieve -> grade -> generate (or refuse)
        return {
            "questions": n_total,
            "pipeline_typical": n_total * 2,
            "pipeline_max": n_total * 2,
            "judge_calls": n_total,
        }
    if variant == "agentic":
        # Typical: router (1) + grade (1) + generate (~0.8) [+ web/rewrite avg] ~= 3.5 calls/q
        # Worst-case: router (1) + (1 + max_retries) * grade + max_retries * rewrite + web grade (1) + generate (1)
        worst_per_q = 1 + (1 + max_retries) + max_retries + 1 + 1
        typ_per_q = 3.5
        return {
            "questions": n_total,
            "pipeline_typical": math.ceil(n_total * typ_per_q),
            "pipeline_max": n_total * worst_per_q,
            "judge_calls": n_total,
        }
    raise ValueError(f"Unknown variant '{variant}' for budget estimation.")


def estimate_budget(
    *,
    variants: list[str],
    split: str = "test",
    dataset_path: Path = DEFAULT_DATASET_JSONL,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Compute pipeline/judge call counts and days required at configured per-model RPD limits."""
    cfg = settings or get_settings()
    rows = load_eval_dataset(split=split, dataset_jsonl_path=dataset_path)  # type: ignore[arg-type]
    cat_counts = dict(Counter(r["category"] for r in rows))

    breakdown: dict[str, dict[str, int]] = {}
    tot_pipe_typ = 0
    tot_pipe_max = 0
    tot_judge = 0
    for var in variants:
        prof = _variant_call_profile(var, rows, cfg.MAX_RETRIES)
        breakdown[var] = prof
        tot_pipe_typ += prof["pipeline_typical"]
        tot_pipe_max += prof["pipeline_max"]
        tot_judge += prof["judge_calls"]

    pipe_canon = canonical_model_name(cfg.PIPELINE_MODEL)
    judge_canon = canonical_model_name(cfg.JUDGE_MODEL)
    pipe_limits = cfg.get_model_rate_limits(pipe_canon)
    judge_limits = cfg.get_model_rate_limits(judge_canon)
    pipe_rpd = pipe_limits["rpd"]
    judge_rpd = judge_limits["rpd"]

    same_model = pipe_canon == judge_canon
    if same_model:
        combined_typ = tot_pipe_typ + tot_judge
        combined_max = tot_pipe_max + tot_judge
        pipe_days_typ = math.ceil(combined_typ / pipe_rpd) if pipe_rpd > 0 else None
        pipe_days_max = math.ceil(combined_max / pipe_rpd) if pipe_rpd > 0 else None
        judge_days = pipe_days_typ
        total_days_typ = pipe_days_typ
        total_days_max = pipe_days_max
    else:
        pipe_days_typ = math.ceil(tot_pipe_typ / pipe_rpd) if pipe_rpd > 0 else None
        pipe_days_max = math.ceil(tot_pipe_max / pipe_rpd) if pipe_rpd > 0 else None
        judge_days = math.ceil(tot_judge / judge_rpd) if judge_rpd > 0 else None
        known_typ = [d for d in (pipe_days_typ, judge_days) if d is not None]
        known_max = [d for d in (pipe_days_max, judge_days) if d is not None]
        total_days_typ = max(known_typ) if known_typ else None
        total_days_max = max(known_max) if known_max else None

    return {
        "split": split,
        "dataset_total": len(rows),
        "category_counts": cat_counts,
        "breakdown": breakdown,
        "total_pipeline_typical": tot_pipe_typ,
        "total_pipeline_max": tot_pipe_max,
        "total_judge_calls": tot_judge,
        "pipeline_model": pipe_canon,
        "pipeline_rpd": pipe_rpd,
        "judge_model": judge_canon,
        "judge_rpd": judge_rpd,
        "same_model": same_model,
        "pipeline_days_typical": pipe_days_typ,
        "pipeline_days_max": pipe_days_max,
        "judge_days": judge_days,
        "total_days_typical": total_days_typ,
        "total_days_max": total_days_max,
    }


def main() -> int:
    """CLI entry point for `evals/estimate_budget.py`."""
    parser = argparse.ArgumentParser(description="Estimate evaluation LLM call budgets and days needed")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["baseline", "hybrid", "graded", "agentic"],
        choices=["closedbook", "baseline", "hybrid", "graded", "agentic"],
    )
    parser.add_argument("--split", default="test", choices=["all", "dev", "test"])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_JSONL)
    args = parser.parse_args()

    res = estimate_budget(
        variants=args.variants,
        split=args.split,
        dataset_path=args.dataset,
    )

    console.print(
        f"[bold cyan]Dataset ({res['split']}):[/bold cyan] {res['dataset_total']} questions "
        f"({res['category_counts']})"
    )

    tbl = Table(title=f"Evaluation Call Budget ({res['split']} split)")
    tbl.add_column("Variant", style="bold")
    tbl.add_column("Questions", justify="right")
    tbl.add_column("Pipeline Calls (Typ / Max)", justify="right")
    tbl.add_column("Judge Calls", justify="right")
    for var, prof in res["breakdown"].items():
        tbl.add_row(
            var,
            str(prof["questions"]),
            f"{prof['pipeline_typical']} / {prof['pipeline_max']}",
            str(prof["judge_calls"]),
        )
    tbl.add_row(
        "TOTAL",
        "—",
        f"{res['total_pipeline_typical']} / {res['total_pipeline_max']}",
        str(res["total_judge_calls"]),
        style="bold",
    )
    console.print(tbl)

    pipe_rpd_str = f"{res['pipeline_rpd']} RPD" if res["pipeline_rpd"] > 0 else "RPD unset (0)"
    judge_rpd_str = f"{res['judge_rpd']} RPD" if res["judge_rpd"] > 0 else "RPD unset (0)"
    p_days = (
        f"{res['pipeline_days_typical']} day(s) typ / {res['pipeline_days_max']} day(s) max"
        if res["pipeline_days_typical"] is not None
        else "unknown (set RPD in config/.env)"
    )
    j_days = (
        f"{res['judge_days']} day(s)"
        if res["judge_days"] is not None
        else "unknown (set GEMINI_RPD_LIMIT / MODEL_RATE_LIMITS from AI Studio)"
    )
    console.print(
        f"[bold]Pipeline model:[/bold] {res['pipeline_model']} ({pipe_rpd_str}) -> {p_days}\n"
        f"[bold]Judge model:[/bold]    {res['judge_model']} ({judge_rpd_str}) -> {j_days}"
    )
    if res["total_days_typical"] is not None:
        console.print(
            f"[bold green]Estimated total wall-clock days (parallel quotas if separate providers):[/bold green] "
            f"{res['total_days_typical']} day(s) typical / {res['total_days_max']} day(s) worst-case"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
