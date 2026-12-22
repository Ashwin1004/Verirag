"""Estimate per-role and per-model LLM call budgets and days needed for evaluation."""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import Settings, get_role_model, get_settings  # noqa: E402
from backend.app.llm import canonical_model_name  # noqa: E402
from evals.dataset import DEFAULT_DATASET_JSONL, load_eval_dataset  # noqa: E402

console = Console()


def _variant_role_calls(
    variant: str,
    rows: list[dict[str, Any]],
    max_retries: int,
) -> dict[str, tuple[int, int]]:
    """Return `{role: (typical_calls, max_calls)}` for one variant."""
    n_total = len(rows)
    if variant == "closedbook":
        n_eval = sum(1 for r in rows if r.get("category") in ("book", "web"))
        return {"generator": (n_eval, n_eval), "judge": (n_eval, n_eval)}
    if variant in ("baseline", "hybrid"):
        return {"generator": (n_total, n_total), "judge": (n_total, n_total)}
    if variant == "graded":
        return {
            "grader": (n_total, n_total),
            "generator": (n_total, n_total),
            "judge": (n_total, n_total),
        }
    if variant == "agentic":
        # router: 1/q
        # grader: ~1.5/q typical (initial grade + ~0.5 rewrite/web re-grades), max (1 + max_retries + 1)/q
        # rewrite: ~0.4/q typical, max max_retries/q
        # generator: ~0.8/q typical (answered or direct), max 1/q
        # judge: 1/q
        return {
            "router": (n_total, n_total),
            "grader": (math.ceil(n_total * 1.5), n_total * (1 + max_retries + 1)),
            "rewrite": (math.ceil(n_total * 0.4), n_total * max_retries),
            "generator": (math.ceil(n_total * 0.8), n_total),
            "judge": (n_total, n_total),
        }
    if variant in ("agentic_v2", "agentic_v2_noguard", "agentic_v2_nofaith"):
        has_faith = variant != "agentic_v2_nofaith"
        roles_dict = {
            "router": (n_total, n_total),
            "grader": (math.ceil(n_total * 1.5), n_total * (1 + max_retries + 1)),
            "rewrite": (math.ceil(n_total * 0.4), n_total * max_retries),
            "generator": (math.ceil(n_total * (0.9 if has_faith else 0.8)), n_total * (2 if has_faith else 1)),
            "judge": (n_total, n_total),
        }
        if has_faith:
            roles_dict["faithfulness"] = (math.ceil(n_total * 0.9), n_total * 2)
        return roles_dict
    if variant == "agentic_distilled":
        return {
            "router": (n_total, n_total),
            "rewrite": (math.ceil(n_total * 0.4), n_total * max_retries),
            "generator": (math.ceil(n_total * 0.9), n_total * 2),
            "faithfulness": (math.ceil(n_total * 0.9), n_total * 2),
            "judge": (n_total, n_total),
        }
    raise ValueError(f"Unknown variant '{variant}' for budget estimation.")


def estimate_budget(
    *,
    variants: list[str],
    split: str = "test",
    dataset_path: Path = DEFAULT_DATASET_JSONL,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Compute per-variant and per-model call budgets with ROUTER/GRADER/REWRITE counted against their own models."""
    cfg = settings or get_settings()
    rows = load_eval_dataset(split=split, dataset_jsonl_path=dataset_path)  # type: ignore[arg-type]
    cat_counts = dict(Counter(r["category"] for r in rows))

    role_to_model: dict[str, str] = {
        role: canonical_model_name(get_role_model(role, cfg))  # type: ignore[arg-type]
        for role in ("router", "grader", "rewrite", "generator", "faithfulness", "judge")
    }

    variant_breakdown: dict[str, dict[str, Any]] = {}
    calls_by_model: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"roles": set(), "typ": 0, "max": 0}
    )

    tot_pipe_typ = 0
    tot_pipe_max = 0
    tot_judge = 0

    for var in variants:
        role_calls = _variant_role_calls(var, rows, cfg.MAX_RETRIES)
        var_pipe_typ = sum(t for r, (t, _m) in role_calls.items() if r != "judge")
        var_pipe_max = sum(m for r, (_t, m) in role_calls.items() if r != "judge")
        var_judge = role_calls["judge"][0]
        tot_pipe_typ += var_pipe_typ
        tot_pipe_max += var_pipe_max
        tot_judge += var_judge

        variant_breakdown[var] = {
            "questions": role_calls["judge"][0],
            "role_calls": role_calls,
            "pipeline_typical": var_pipe_typ,
            "pipeline_max": var_pipe_max,
            "judge_calls": var_judge,
        }
        for role, (t_cnt, m_cnt) in role_calls.items():
            mod = role_to_model[role]
            calls_by_model[mod]["roles"].add(role)
            calls_by_model[mod]["typ"] += t_cnt
            calls_by_model[mod]["max"] += m_cnt

    model_summary: dict[str, dict[str, Any]] = {}
    days_typ_list: list[int] = []
    days_max_list: list[int] = []
    for mod, info in calls_by_model.items():
        limits = cfg.get_model_rate_limits(mod)
        rpd = limits["rpd"]
        d_typ = math.ceil(info["typ"] / rpd) if rpd > 0 else None
        d_max = math.ceil(info["max"] / rpd) if rpd > 0 else None
        if d_typ is not None:
            days_typ_list.append(d_typ)
        if d_max is not None:
            days_max_list.append(d_max)
        model_summary[mod] = {
            "roles": sorted(info["roles"]),
            "calls_typical": info["typ"],
            "calls_max": info["max"],
            "rpd_limit": rpd,
            "missing_limits": cfg.get_missing_limits(mod),
            "days_typical": d_typ,
            "days_max": d_max,
        }

    return {
        "split": split,
        "dataset_total": len(rows),
        "category_counts": cat_counts,
        "role_to_model": role_to_model,
        "breakdown": variant_breakdown,
        "model_summary": model_summary,
        "total_pipeline_typical": tot_pipe_typ,
        "total_pipeline_max": tot_pipe_max,
        "total_judge_calls": tot_judge,
        "total_days_typical": max(days_typ_list) if len(days_typ_list) == len(model_summary) and days_typ_list else None,
        "total_days_max": max(days_max_list) if len(days_max_list) == len(model_summary) and days_max_list else None,
    }


def main() -> int:
    """CLI entry point for `evals/estimate_budget.py`."""
    parser = argparse.ArgumentParser(description="Estimate evaluation LLM call budgets per role and model")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["baseline", "hybrid", "graded", "agentic"],
        choices=[
            "closedbook",
            "baseline",
            "hybrid",
            "graded",
            "agentic",
            "agentic_v2",
            "agentic_v2_noguard",
            "agentic_v2_nofaith",
        ],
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

    var_tbl = Table(title=f"Per-Variant Call Budget ({res['split']} split)")
    var_tbl.add_column("Variant", style="bold")
    var_tbl.add_column("Questions", justify="right")
    var_tbl.add_column("Pipeline Calls (Typ / Max)", justify="right")
    var_tbl.add_column("Judge Calls", justify="right")
    var_tbl.add_column("Role Breakdown (Typ / Max)")
    for var, prof in res["breakdown"].items():
        role_str = ", ".join(
            f"{r}={t}/{m}" for r, (t, m) in prof["role_calls"].items() if r != "judge"
        )
        var_tbl.add_row(
            var,
            str(prof["questions"]),
            f"{prof['pipeline_typical']} / {prof['pipeline_max']}",
            str(prof["judge_calls"]),
            role_str,
        )
    var_tbl.add_row(
        "TOTAL",
        "—",
        f"{res['total_pipeline_typical']} / {res['total_pipeline_max']}",
        str(res['total_judge_calls']),
        "—",
        style="bold",
    )
    console.print(var_tbl)

    mod_tbl = Table(title="Per-Model Quota & Days Needed")
    mod_tbl.add_column("Model", style="bold")
    mod_tbl.add_column("Roles")
    mod_tbl.add_column("Calls (Typ / Max)", justify="right")
    mod_tbl.add_column("RPD Limit", justify="right")
    mod_tbl.add_column("Days Needed (Typ / Max)", justify="right")
    for mod, info in res["model_summary"].items():
        rpd_str = str(info["rpd_limit"]) if info["rpd_limit"] > 0 else "[red]unset (0)[/red]"
        days_str = (
            f"{info['days_typical']} / {info['days_max']}"
            if info["days_typical"] is not None
            else "[red]missing RPD[/red]"
        )
        mod_tbl.add_row(
            mod,
            ", ".join(info["roles"]),
            f"{info['calls_typical']} / {info['calls_max']}",
            rpd_str,
            days_str,
        )
    console.print(mod_tbl)

    if res["total_days_typical"] is not None:
        console.print(
            f"[bold green]Estimated total wall-clock days (parallel quotas):[/bold green] "
            f"{res['total_days_typical']} day(s) typ / {res['total_days_max']} day(s) max"
        )
    else:
        console.print(
            "[bold yellow]Some active models are missing RPD limits (0); fill them in backend/app/config.py or .env.[/bold yellow]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
