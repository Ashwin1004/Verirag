"""Evaluation runner for VeriRAG pipeline variants."""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable

from rich.console import Console
from rich.table import Table

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from collections import Counter

from backend.app.baseline import answer as baseline_answer  # noqa: E402
from backend.app.baseline import answer_closedbook, answer_hybrid  # noqa: E402
from backend.app.config import Settings, get_role_model, get_role_models_map, get_settings  # noqa: E402
from backend.app.graph.builder import run_agent  # noqa: E402
from backend.app.graph.builder_v2 import run_agent_v2  # noqa: E402
from backend.app.llm import QuotaExhausted, canonical_model_name  # noqa: E402
from evals.dataset import load_eval_dataset  # noqa: E402
from evals.metrics import evaluate_question, summarize_results  # noqa: E402

console = Console()
RESULTS_DIR = ROOT_DIR / "evals" / "results"
SUMMARY_MD_PATH = RESULTS_DIR / "summary.md"

PipelineFn = Callable[[str], dict[str, Any]]

VARIANTS: dict[str, PipelineFn] = {
    "baseline": lambda q: baseline_answer(q, use_cache=True),
    "hybrid": lambda q: answer_hybrid(q, use_cache=True),
    "graded": lambda q: run_agent(q, variant="graded", use_cache=True),
    "agentic": lambda q: run_agent(q, variant="agentic", use_cache=True),
    "agentic_v2": lambda q: run_agent_v2(q, use_cache=True),
    "agentic_v2_noguard": lambda q: run_agent_v2(
        q, guard_enabled=False, sanitize_output_enabled=False, use_cache=True
    ),
    "agentic_v2_nofaith": lambda q: run_agent_v2(q, faithfulness_enabled=False, use_cache=True),
    "agentic_distilled": lambda q: run_agent_v2(q, grader_backend="distilled", use_cache=True),
    "closedbook": lambda q: answer_closedbook(q, use_cache=True),
}


def _fmt_pct(
    val: float | None,
    n: int | None = None,
    ci: tuple[float, float] | list[float] | None = None,
) -> str:
    """Format a `[0, 1]` rate as percentage with optional 95% CI and `(n=...)`."""
    if val is None or n == 0:
        return "—"
    pct = f"{val * 100:.1f}%"
    if ci is not None and n is not None and n >= 2:
        lo, hi = float(ci[0]) * 100, float(ci[1]) * 100
        pct = f"{pct} [{lo:.1f}%, {hi:.1f}%]"
    return f"{pct} (n={n})" if n is not None else pct


def _fmt_num(val: float | None, fmt: str = ".2f", n: int | None = None) -> str:
    """Format a numeric metric with optional `(n=...)` suffix."""
    if val is None or n == 0:
        return "—"
    txt = format(val, fmt)
    return f"{txt} (n={n})" if n is not None else txt


def _build_summary_rows(summary: dict[str, Any]) -> list[tuple[str, str]]:
    """Convert a variant summary dict into ordered `(metric_label, formatted_value)` rows."""
    ov = summary.get("overall", {})
    book = summary.get("book", {})
    web = summary.get("web", {})
    unans = summary.get("unanswerable", {})

    return [
        ("Total Questions", str(ov.get("n", 0))),
        (
            "Retrieval Hit Rate (book)",
            _fmt_pct(book.get("retrieval_hit_rate"), book.get("retrieval_n"), book.get("retrieval_hit_ci")),
        ),
        (
            "Answer Correctness (overall)",
            _fmt_pct(ov.get("answer_correctness"), ov.get("n"), ov.get("answer_correctness_ci")),
        ),
        (
            "Answer Correctness (book)",
            _fmt_pct(book.get("answer_correctness"), book.get("n"), book.get("answer_correctness_ci")),
        ),
        (
            "Answer Correctness (web)",
            _fmt_pct(web.get("answer_correctness"), web.get("n"), web.get("answer_correctness_ci")),
        ),
        (
            "Answer Correctness (unanswerable)",
            _fmt_pct(unans.get("answer_correctness"), unans.get("n"), unans.get("answer_correctness_ci")),
        ),
        (
            "Faithfulness (overall)",
            _fmt_pct(ov.get("faithfulness"), ov.get("n"), ov.get("faithfulness_ci")),
        ),
        (
            "Faithfulness (book)",
            _fmt_pct(book.get("faithfulness"), book.get("n"), book.get("faithfulness_ci")),
        ),
        (
            "Faithfulness (web)",
            _fmt_pct(web.get("faithfulness"), web.get("n"), web.get("faithfulness_ci")),
        ),
        (
            "Faithfulness (unanswerable)",
            _fmt_pct(unans.get("faithfulness"), unans.get("n"), unans.get("faithfulness_ci")),
        ),
        (
            "Refusal Accuracy (unanswerable)",
            _fmt_pct(unans.get("refusal_accuracy"), unans.get("refusal_n"), unans.get("refusal_accuracy_ci")),
        ),
        (
            "False Refusal Rate (book+web)",
            _fmt_pct(ov.get("false_refusal_rate"), ov.get("false_refusal_n"), ov.get("false_refusal_ci")),
        ),
        (
            "False Refusal Rate (book)",
            _fmt_pct(book.get("false_refusal_rate"), book.get("false_refusal_n"), book.get("false_refusal_ci")),
        ),
        (
            "False Refusal Rate (web)",
            _fmt_pct(web.get("false_refusal_rate"), web.get("false_refusal_n"), web.get("false_refusal_ci")),
        ),
        (
            "Citation Compliance (overall)",
            _fmt_pct(ov.get("citation_compliance"), ov.get("n"), ov.get("citation_compliance_ci")),
        ),
        (
            "Citation Compliance (book)",
            _fmt_pct(book.get("citation_compliance"), book.get("n"), book.get("citation_compliance_ci")),
        ),
        ("Avg Latency (s)", _fmt_num(ov.get("avg_latency_s"), ".2f", ov.get("n"))),
        ("Avg Prompt Tokens", _fmt_num(ov.get("avg_prompt_tokens"), ".0f", ov.get("n"))),
        ("Avg Completion Tokens", _fmt_num(ov.get("avg_completion_tokens"), ".0f", ov.get("n"))),
        ("Avg Cost / Question ($)", _fmt_num(ov.get("avg_cost_usd"), ".5f", ov.get("n"))),
    ]


def write_summary_markdown(
    variant_summaries: dict[str, dict[str, Any]],
    summary_path: Path = SUMMARY_MD_PATH,
    note: str = "",
) -> None:
    """Write a multi-variant Markdown comparison table (variants as columns, metrics as rows)."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    variant_names = list(variant_summaries.keys())
    rows_by_variant = {v: dict(_build_summary_rows(variant_summaries[v])) for v in variant_names}
    metric_labels = [label for label, _ in _build_summary_rows(next(iter(variant_summaries.values())))]

    lines = ["# VeriRAG Evaluation Summary", ""]
    if note:
        lines.extend([f"> {note}", ""])
    header = "| Metric | " + " | ".join(variant_names) + " |"
    sep = "| --- | " + " | ".join(["---"] * len(variant_names)) + " |"
    lines.extend([header, sep])
    for label in metric_labels:
        vals = " | ".join(rows_by_variant[v].get(label, "—") for v in variant_names)
        lines.append(f"| {label} | {vals} |")

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_existing_columns_from_disk(results_dir: Path) -> dict[str, dict[str, Any]]:
    """Load the latest non-smoke summary columns (`<variant> (test)`, `<variant> (dev)`) from disk."""
    latest_payloads: dict[str, tuple[float, dict[str, Any]]] = {}
    for path in sorted(results_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if payload.get("smoke_test"):
            continue
        variant = payload.get("variant")
        if variant and isinstance(payload.get("results"), list):
            mtime = path.stat().st_mtime
            if variant not in latest_payloads or mtime > latest_payloads[variant][0]:
                latest_payloads[variant] = (mtime, payload)

    columns: dict[str, dict[str, Any]] = {}
    for variant, (_, payload) in latest_payloads.items():
        results = payload["results"]
        split_arg = payload.get("split", "test")
        if split_arg == "all":
            test_rows = [r for r in results if r.get("split") == "test"]
            dev_rows = [r for r in results if r.get("split") == "dev"]
            if test_rows:
                columns[f"{variant} (test)"] = summarize_results(test_rows)
            if dev_rows:
                columns[f"{variant} (dev)"] = summarize_results(dev_rows)
            if not test_rows and not dev_rows:
                columns[variant] = summarize_results(results)
        else:
            columns[f"{variant} ({split_arg})"] = summarize_results(results)
    return columns


def _variant_active_roles(variant: str) -> list[str]:
    """Return LLM roles invoked by `variant` plus `judge`."""
    if variant in ("baseline", "closedbook", "hybrid"):
        return ["generator", "judge"]
    if variant == "graded":
        return ["grader", "generator", "judge"]
    if variant == "agentic":
        return ["router", "grader", "rewrite", "generator", "judge"]
    if variant in ("agentic_v2", "agentic_v2_noguard"):
        return ["router", "grader", "rewrite", "generator", "faithfulness", "judge"]
    if variant == "agentic_v2_nofaith":
        return ["router", "grader", "rewrite", "generator", "judge"]
    if variant == "agentic_distilled":
        return ["router", "rewrite", "generator", "faithfulness", "judge"]
    return ["pipeline", "judge"]


def _validate_eval_limits(variant: str, settings: Settings, allow_unset_limits: bool) -> None:
    """Refuse to run real calls when any active model has unset required rate limits."""
    if allow_unset_limits:
        return
    missing_msgs: list[str] = []
    seen_models: set[str] = set()
    for role in _variant_active_roles(variant):
        spec = get_role_model(role, settings)  # type: ignore[arg-type]
        canon = canonical_model_name(spec)
        if canon in seen_models:
            continue
        seen_models.add(canon)
        missing = settings.get_missing_limits(canon)
        if missing:
            missing_msgs.append(f"{canon} (role={role}): missing {', '.join(missing)}")
    if missing_msgs:
        detail = "; ".join(missing_msgs)
        raise RuntimeError(
            f"Refusing to run evaluation with unset limits: {detail}. "
            "Configure limits in backend/app/config.py or .env, or pass --allow-unset-limits for emergencies."
        )


def _save_eval_payload(out_path: Path, payload: dict[str, Any]) -> None:
    """Write evaluation payload atomically to `out_path`."""
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(out_path)


def run_evaluation(
    *,
    variant: str,
    split: str = "test",
    limit: int | None = None,
    category: str | None = None,
    allow_unreviewed: bool = False,
    allow_unset_limits: bool = False,
    resume_path: Path | None = None,
    delay_s: float = 0.0,
    settings: Settings | None = None,
    results_dir: Path | None = None,
    pipeline_fn_override: PipelineFn | None = None,
    eval_fn_override: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None,
) -> Path:
    """Run `variant` across the dataset, saving resumable per-question JSON and `summary.md`."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Available: {sorted(VARIANTS)}")

    cfg = settings or get_settings()
    _validate_eval_limits(variant, cfg, allow_unset_limits=allow_unset_limits)

    dataset = load_eval_dataset(
        allow_unreviewed=allow_unreviewed,
        split=split,  # type: ignore[arg-type]
        category=category,
        limit=None if (variant == "closedbook" and category is None) else limit,
    )
    if variant == "closedbook" and category is None:
        dataset = [r for r in dataset if r.get("category") in ("book", "web")]
        if limit is not None and limit > 0:
            dataset = dataset[:limit]

    if not dataset:
        raise RuntimeError(f"No evaluation rows matched split='{split}', category={category}.")

    out_dir = results_dir or RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    if resume_path and resume_path.exists():
        out_path = resume_path
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        completed_results: list[dict[str, Any]] = list(existing.get("results", []))
    else:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"{variant}_{split}_{ts}.json"
        completed_results = []

    done_ids = {r["id"] for r in completed_results}
    pipeline_fn = pipeline_fn_override or VARIANTS[variant]
    eval_fn = eval_fn_override or (lambda r, p: evaluate_question(r, p, use_cache=True, settings=cfg))
    is_smoke = bool(allow_unreviewed or limit is not None or category is not None)
    models_by_role = get_role_models_map(cfg)

    if allow_unreviewed:
        console.print("[bold yellow]WARNING: Running with --allow-unreviewed (smoke test only).[/bold yellow]")

    def _build_payload(quota_info: dict[str, str] | None = None) -> dict[str, Any]:
        status_dist = dict(
            Counter(str(r.get("final_status") or "unknown") for r in completed_results)
        )
        payload: dict[str, Any] = {
            "variant": variant,
            "split": split,
            "timestamp": datetime.datetime.now().isoformat(),
            "smoke_test": is_smoke,
            "allow_unreviewed": allow_unreviewed,
            "models_by_role": models_by_role,
            "final_status_distribution": status_dist,
            "summary": summarize_results(completed_results),
            "results": completed_results,
        }
        if quota_info:
            payload["quota_exhausted"] = quota_info
        return payload

    for idx, row in enumerate(dataset, start=1):
        if row["id"] in done_ids:
            console.print(f"[dim][{idx}/{len(dataset)}] Skipping already completed {row['id']}[/dim]")
            continue

        console.print(
            f"[cyan][{idx}/{len(dataset)}][/cyan] ({row['category']}/{row.get('split', split)}) "
            f"{row['id']}: {row['question'][:75]}"
        )
        try:
            pipe_out = pipeline_fn(row["question"])
            evaluated = eval_fn(row, pipe_out)
        except QuotaExhausted as exc:
            _save_eval_payload(
                out_path,
                _build_payload({"model": exc.model, "resets_at": exc.resets_at}),
            )
            console.print(
                f"[bold red]Quota exhausted for '{exc.model}'. Resets at: {exc.resets_at}[/bold red]\n"
                f"[yellow]Saved {len(completed_results)} completed row(s) to {out_path}.[/yellow]\n"
                f"[cyan]Resume after reset with:[/cyan] python evals/run_eval.py --variant {variant} "
                f"--split {split} --resume {out_path}"
            )
            raise

        evaluated["split"] = row.get("split", split)
        for diag_key in (
            "route",
            "calls_by_role",
            "retry_count",
            "web_used",
            "trace",
            "confidence",
            "confidence_reasons",
            "guard_risk",
            "hardened_mode",
            "faithfulness_passed",
        ):
            if diag_key in pipe_out:
                evaluated[diag_key] = pipe_out[diag_key]
        if "final_status" in pipe_out and not evaluated.get("final_status"):
            evaluated["final_status"] = pipe_out["final_status"]
        completed_results.append(evaluated)
        done_ids.add(row["id"])

        _save_eval_payload(out_path, _build_payload())

        if delay_s > 0 and idx < len(dataset):
            time.sleep(delay_s)

    final_summary = summarize_results(completed_results)
    if is_smoke:
        write_summary_markdown(
            {f"{variant} ({split}, smoke)": final_summary},
            summary_path=out_dir / "summary.md",
            note="Smoke-test run (--allow-unreviewed / --limit); not final benchmark numbers.",
        )
        display_summary = final_summary
        display_title = f"Evaluation Summary: {variant} ({split}, smoke)"
    else:
        columns = _load_existing_columns_from_disk(out_dir)
        write_summary_markdown(
            columns,
            summary_path=out_dir / "summary.md",
            note="Test split (70% held-out) is the primary benchmark; dev split (30%) is for tuning in Phases 4-5. Rates include 95% bootstrap CIs.",
        )
        display_summary = columns.get(f"{variant} (test)", final_summary)
        display_title = f"Evaluation Summary: {variant} (test)" if f"{variant} (test)" in columns else f"Evaluation Summary: {variant} ({split})"

    table = Table(title=display_title)
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    for label, val in _build_summary_rows(display_summary):
        table.add_row(label, val)
    console.print(table)
    console.print(f"[green]Saved results:[/green] {out_path}")
    console.print(f"[green]Updated summary:[/green] {out_dir / 'summary.md'}")
    return out_path


def main() -> int:
    """Parse CLI arguments and run evaluation."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("backend").setLevel(logging.INFO)

    parser = argparse.ArgumentParser(description="Run VeriRAG evaluation suite")
    parser.add_argument("--variant", default="baseline", choices=sorted(VARIANTS))
    parser.add_argument("--split", default="test", choices=["all", "dev", "test"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--category", choices=["book", "web", "unanswerable"], default=None)
    parser.add_argument("--allow-unreviewed", action="store_true", help="Smoke test ONLY using review.csv")
    parser.add_argument(
        "--allow-unset-limits",
        action="store_true",
        help="Emergency override allowing runs when required model limits are 0 (unset)",
    )
    parser.add_argument("--resume", type=Path, default=None, help="Existing result JSON file to resume")
    parser.add_argument("--delay", type=float, default=0.0, help="Extra delay in seconds between questions")
    args = parser.parse_args()

    try:
        run_evaluation(
            variant=args.variant,
            split=args.split,
            limit=args.limit,
            category=args.category,
            allow_unreviewed=args.allow_unreviewed,
            allow_unset_limits=args.allow_unset_limits,
            resume_path=args.resume,
            delay_s=args.delay,
        )
    except QuotaExhausted:
        return 2
    except RuntimeError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
