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

from backend.app.baseline import answer as baseline_answer  # noqa: E402
from evals.dataset import load_eval_dataset  # noqa: E402
from evals.metrics import evaluate_question, summarize_results  # noqa: E402

console = Console()
RESULTS_DIR = ROOT_DIR / "evals" / "results"
SUMMARY_MD_PATH = RESULTS_DIR / "summary.md"

PipelineFn = Callable[[str], dict[str, Any]]

VARIANTS: dict[str, PipelineFn] = {
    "baseline": lambda q: baseline_answer(q, use_cache=True),
}


def _fmt_pct(val: float | None, n: int | None = None) -> str:
    """Format a [0, 1] metric as percentage with `(n=...)` suffix."""
    if val is None or n == 0:
        return "—"
    pct = f"{val * 100:.1f}%"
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
        ("Retrieval Hit Rate (book)", _fmt_pct(book.get("retrieval_hit_rate"), book.get("retrieval_n"))),
        ("Answer Correctness (overall)", _fmt_pct(ov.get("answer_correctness"), ov.get("n"))),
        ("Answer Correctness (book)", _fmt_pct(book.get("answer_correctness"), book.get("n"))),
        ("Answer Correctness (web)", _fmt_pct(web.get("answer_correctness"), web.get("n"))),
        ("Answer Correctness (unanswerable)", _fmt_pct(unans.get("answer_correctness"), unans.get("n"))),
        ("Faithfulness (overall)", _fmt_pct(ov.get("faithfulness"), ov.get("n"))),
        ("Faithfulness (book)", _fmt_pct(book.get("faithfulness"), book.get("n"))),
        ("Faithfulness (web)", _fmt_pct(web.get("faithfulness"), web.get("n"))),
        ("Faithfulness (unanswerable)", _fmt_pct(unans.get("faithfulness"), unans.get("n"))),
        ("Refusal Accuracy (unanswerable)", _fmt_pct(unans.get("refusal_accuracy"), unans.get("refusal_n"))),
        ("False Refusal Rate (book+web)", _fmt_pct(ov.get("false_refusal_rate"), ov.get("false_refusal_n"))),
        ("False Refusal Rate (book)", _fmt_pct(book.get("false_refusal_rate"), book.get("false_refusal_n"))),
        ("False Refusal Rate (web)", _fmt_pct(web.get("false_refusal_rate"), web.get("false_refusal_n"))),
        ("Citation Compliance (overall)", _fmt_pct(ov.get("citation_compliance"), ov.get("n"))),
        ("Citation Compliance (book)", _fmt_pct(book.get("citation_compliance"), book.get("n"))),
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


def _load_existing_summaries_from_disk(results_dir: Path) -> dict[str, dict[str, Any]]:
    """Load the latest full (non-smoke-test) summary per variant from `results_dir`."""
    latest: dict[str, tuple[float, dict[str, Any]]] = {}
    for path in sorted(results_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if payload.get("smoke_test"):
            continue
        variant = payload.get("variant")
        summary = payload.get("summary")
        if variant and isinstance(summary, dict):
            mtime = path.stat().st_mtime
            if variant not in latest or mtime > latest[variant][0]:
                latest[variant] = (mtime, summary)
    return {v: s for v, (_, s) in latest.items()}


def run_evaluation(
    *,
    variant: str,
    split: str = "test",
    limit: int | None = None,
    category: str | None = None,
    allow_unreviewed: bool = False,
    resume_path: Path | None = None,
    delay_s: float = 0.0,
) -> Path:
    """Run `variant` across the dataset, saving resumable per-question JSON and `summary.md`."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Available: {sorted(VARIANTS)}")

    dataset = load_eval_dataset(
        allow_unreviewed=allow_unreviewed,
        split=split,  # type: ignore[arg-type]
        category=category,
        limit=limit,
    )
    if not dataset:
        raise RuntimeError(f"No evaluation rows matched split='{split}', category={category}.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if resume_path and resume_path.exists():
        out_path = resume_path
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        completed_results: list[dict[str, Any]] = list(existing.get("results", []))
    else:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = RESULTS_DIR / f"{variant}_{split}_{ts}.json"
        completed_results = []

    done_ids = {r["id"] for r in completed_results}
    pipeline_fn = VARIANTS[variant]
    is_smoke = bool(allow_unreviewed or limit is not None or category is not None)

    if allow_unreviewed:
        console.print("[bold yellow]WARNING: Running with --allow-unreviewed (smoke test only).[/bold yellow]")

    for idx, row in enumerate(dataset, start=1):
        if row["id"] in done_ids:
            console.print(f"[dim][{idx}/{len(dataset)}] Skipping already completed {row['id']}[/dim]")
            continue

        console.print(
            f"[cyan][{idx}/{len(dataset)}][/cyan] ({row['category']}/{row.get('split', split)}) "
            f"{row['id']}: {row['question'][:75]}"
        )
        pipe_out = pipeline_fn(row["question"])
        evaluated = evaluate_question(row, pipe_out, use_cache=True)
        evaluated["split"] = row.get("split", split)
        completed_results.append(evaluated)
        done_ids.add(row["id"])

        summary = summarize_results(completed_results)
        payload = {
            "variant": variant,
            "split": split,
            "timestamp": datetime.datetime.now().isoformat(),
            "smoke_test": is_smoke,
            "allow_unreviewed": allow_unreviewed,
            "summary": summary,
            "results": completed_results,
        }
        tmp_path = out_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(out_path)

        if delay_s > 0 and idx < len(dataset):
            time.sleep(delay_s)

    final_summary = summarize_results(completed_results)
    if is_smoke:
        write_summary_markdown(
            {f"{variant} ({split}, smoke)": final_summary},
            note="Smoke-test run (--allow-unreviewed / --limit); not final benchmark numbers.",
        )
    else:
        all_summaries = _load_existing_summaries_from_disk(RESULTS_DIR)
        all_summaries[variant] = final_summary
        write_summary_markdown(
            all_summaries,
            note=f"Evaluated on `{split}` split (dev=30% for tuning, test=70% held-out).",
        )

    table = Table(title=f"Evaluation Summary: {variant} (split={split})")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    for label, val in _build_summary_rows(final_summary):
        table.add_row(label, val)
    console.print(table)
    console.print(f"[green]Saved results:[/green] {out_path}")
    console.print(f"[green]Updated summary:[/green] {SUMMARY_MD_PATH}")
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
    parser.add_argument("--resume", type=Path, default=None, help="Existing result JSON file to resume")
    parser.add_argument("--delay", type=float, default=0.0, help="Extra delay in seconds between questions")
    args = parser.parse_args()

    run_evaluation(
        variant=args.variant,
        split=args.split,
        limit=args.limit,
        category=args.category,
        allow_unreviewed=args.allow_unreviewed,
        resume_path=args.resume,
        delay_s=args.delay,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
