"""Offline statistical analysis, failure taxonomy, and chart generator for saved eval runs (no API calls)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evals.analysis.stats import (  # noqa: E402
    bootstrap_ci,
    mcnemar_exact,
    minimum_detectable_effect,
    paired_bootstrap_diff,
    wilson_ci,
)
from evals.judge_agreement import compute_judge_agreement  # noqa: E402

RESULTS_DIR = ROOT_DIR / "evals" / "results"
DOCS_DIR = ROOT_DIR / "docs"
IMG_DIR = DOCS_DIR / "img"
FAILURES_CSV = ROOT_DIR / "evals" / "analysis" / "failures.csv"
RESULTS_MD = DOCS_DIR / "RESULTS.md"
AUDIT_CSV = ROOT_DIR / "evals" / "judge_audit.csv"


def load_latest_variant_results(
    results_dir: Path = RESULTS_DIR,
    variants: tuple[str, ...] = ("baseline", "hybrid", "graded", "agentic", "agentic_v2"),
    split: str = "test",
) -> dict[str, dict[str, Any]]:
    """Load the latest non-smoke payload per variant for `split`."""
    found: dict[str, tuple[float, dict[str, Any]]] = {}
    for path in sorted(results_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if payload.get("smoke_test"):
            continue
        var = str(payload.get("variant") or "")
        if var not in variants:
            continue
        rows = [r for r in (payload.get("results") or []) if r.get("split", payload.get("split")) == split]
        if not rows:
            continue
        mtime = path.stat().st_mtime
        if var not in found or mtime > found[var][0]:
            p_copy = dict(payload)
            p_copy["results"] = rows
            found[var] = (mtime, p_copy)
    return {k: v[1] for k, v in found.items()}


def classify_failure(row: dict[str, Any]) -> str:
    """Deterministically categorize a failed or notable result row."""
    cat = row.get("category", "")
    ret_hit = row.get("retrieval_hit")
    correct = int(row.get("correct", 0))
    faithful = int(row.get("faithful", 0))
    refused = int(row.get("refused", 0))
    web_used = bool(row.get("web_used", False))
    trace = row.get("trace") or []

    if cat == "unanswerable" and refused == 0 and correct == 0:
        return "answered_unanswerable"
    if cat in ("book", "web") and refused == 1:
        return "wrong_refusal"
    if cat == "book" and web_used and ret_hit == 1:
        return "unnecessary_web_use"

    # Inspect grader trace decisions if available
    grade_events = [e for e in trace if e.get("node") == "grade"]
    if grade_events:
        last_dec = str(grade_events[0].get("decision", ""))
        if cat == "book" and ret_hit == 1 and "sufficient=False" in last_dec:
            return "grader_too_strict"
        if "sufficient=True" in last_dec and correct == 0 and faithful == 1:
            return "grader_too_lenient"

    if cat == "book" and ret_hit == 0:
        return "retrieval_miss"
    if faithful == 0 and correct == 0:
        return "generator_ignored_context"
    if "not supported" in str(row.get("correct_reason", "")).lower() and refused == 1:
        return "judge_disagreement_suspected"
    return "generator_ignored_context" if faithful == 0 else "other_failure"


def build_failure_taxonomy(
    variants_data: dict[str, dict[str, Any]],
    out_csv: Path = FAILURES_CSV,
) -> dict[str, dict[str, int]]:
    """Write `evals/analysis/failures.csv` for all incorrect/unfaithful rows and return counts."""
    rows_out: list[dict[str, str]] = []
    counts_by_variant: dict[str, dict[str, int]] = {}

    for var, payload in variants_data.items():
        c = Counter()
        for r in payload["results"]:
            if int(r.get("correct", 1)) == 1 and int(r.get("faithful", 1)) == 1:
                continue
            label = classify_failure(r)
            c[label] += 1
            rows_out.append(
                {
                    "variant": var,
                    "id": str(r.get("id", "")),
                    "category": str(r.get("category", "")),
                    "failure_type": label,
                    "correct": str(r.get("correct", "")),
                    "faithful": str(r.get("faithful", "")),
                    "refused": str(r.get("refused", "")),
                    "retrieval_hit": str(r.get("retrieval_hit", "")),
                    "correct_reason": str(r.get("correct_reason", "")),
                    "faithful_reason": str(r.get("faithful_reason", "")),
                    "my_note": "",
                }
            )
        counts_by_variant[var] = dict(c)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "variant",
        "id",
        "category",
        "failure_type",
        "correct",
        "faithful",
        "refused",
        "retrieval_hit",
        "correct_reason",
        "faithful_reason",
        "my_note",
    ]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    return counts_by_variant


def compare_variants_paired(
    data_a: dict[str, dict[str, Any]],
    data_b: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compare two variants on identical question IDs across key metrics and slices."""
    by_id_a = {r["id"]: r for r in data_a["results"]}
    by_id_b = {r["id"]: r for r in data_b["results"]}
    shared_ids = sorted(set(by_id_a) & set(by_id_b))
    rows_a = [by_id_a[i] for i in shared_ids]
    rows_b = [by_id_b[i] for i in shared_ids]

    specs = [
        ("correct", "overall", None),
        ("correct", "book", lambda r: r["category"] == "book"),
        ("correct", "web", lambda r: r["category"] == "web"),
        ("correct", "unanswerable", lambda r: r["category"] == "unanswerable"),
        ("faithful", "overall", None),
        ("refused", "unanswerable (refusal acc)", lambda r: r["category"] == "unanswerable"),
        ("refused", "book+web (false refusal)", lambda r: r["category"] in ("book", "web")),
        ("citation_compliant", "overall", None),
    ]
    out: list[dict[str, Any]] = []
    for key, scope, pred in specs:
        sub_a = [int(r.get(key, 0)) for r in rows_a if pred is None or pred(r)]
        sub_b = [int(r.get(key, 0)) for r in rows_b if pred is None or pred(r)]
        if not sub_a:
            continue
        pdiff = paired_bootstrap_diff(sub_a, sub_b)
        mc = mcnemar_exact(sub_a, sub_b)
        out.append({"metric": f"{key} ({scope})", **pdiff, "mcnemar_p": mc["p_value"], "discordant": mc["discordant"]})
    return out


def generate_charts(
    variants_data: dict[str, dict[str, Any]],
    img_dir: Path = IMG_DIR,
) -> list[Path]:
    """Generate clean PNG charts (zero book text) into `docs/img/`."""
    img_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    order = [v for v in ("baseline", "hybrid", "graded", "agentic", "agentic_v2") if v in variants_data]
    if not order:
        return saved

    # 1. Ablation correctness & faithfulness bars with 95% CIs
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(order))
    width = 0.35
    for offset, metric, label in ((-width / 2, "correct", "Answer Correctness"), (width / 2, "faithful", "Faithfulness")):
        means, err_lo, err_hi = [], [], []
        for v in order:
            vals = [int(r.get(metric, 0)) for r in variants_data[v]["results"]]
            m = sum(vals) / len(vals)
            ci = bootstrap_ci(vals) or (m, m)
            means.append(m * 100)
            err_lo.append(max(0.0, (m - ci[0]) * 100))
            err_hi.append(max(0.0, (ci[1] - m) * 100))
        ax.bar(x + offset, means, width, yerr=[err_lo, err_hi], capsize=4, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 105)
    ax.set_title("VeriRAG Ablation Performance (Test Split, 95% Bootstrap CI)")
    ax.legend()
    fig.tight_layout()
    p1 = img_dir / "ablation_bars.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Mean latency vs LLM calls per question
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for v in order:
        rows = variants_data[v]["results"]
        mean_lat = float(np.mean([float(r.get("latency_s", 0.0)) for r in rows]))
        mean_calls = float(
            np.mean([sum((r.get("calls_by_role") or {"generator": 1}).values()) for r in rows])
        )
        ax.scatter([mean_calls], [mean_lat], s=90, label=v)
        ax.annotate(v, (mean_calls, mean_lat), textcoords="offset points", xytext=(6, 4))
    ax.set_xlabel("Mean Pipeline LLM Calls / Question")
    ax.set_ylabel("Mean Latency (s)")
    ax.set_title("Latency vs. LLM Calls by Variant")
    fig.tight_layout()
    p2 = img_dir / "latency_vs_calls.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Route distribution for agentic (if present)
    ag_key = "agentic" if "agentic" in variants_data else ("agentic_v2" if "agentic_v2" in variants_data else None)
    if ag_key:
        rows = variants_data[ag_key]["results"]
        rc = Counter(str(r.get("route") or "documents") for r in rows)
        fig, ax = plt.subplots(figsize=(6, 4))
        labels = sorted(rc)
        ax.bar(labels, [rc[k] for k in labels])
        ax.set_ylabel("Question Count")
        ax.set_title(f"Route Distribution ({ag_key}, test n={len(rows)})")
        fig.tight_layout()
        p3 = img_dir / "route_distribution.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved.append(p3)

    return saved


def generate_results_report(
    *,
    results_dir: Path = RESULTS_DIR,
    out_md: Path = RESULTS_MD,
    failures_csv: Path = FAILURES_CSV,
    img_dir: Path = IMG_DIR,
    audit_csv: Path = AUDIT_CSV,
) -> Path:
    """Build `docs/RESULTS.md`, `evals/analysis/failures.csv`, and charts from saved results."""
    data = load_latest_variant_results(results_dir=results_dir)
    if not data:
        raise RuntimeError(f"No saved non-smoke test result JSONs found in {results_dir}.")

    fail_counts = build_failure_taxonomy(data, out_csv=failures_csv)
    charts = generate_charts(data, img_dir=img_dir)

    lines = [
        "# VeriRAG Statistical Evaluation Report",
        "",
        "> **What this does and does not show:** On `n=28` test questions (`14` book, `7` web, `7` unanswerable), "
        "only large effect sizes reach statistical support. Multiple paired comparisons are reported without "
        "multiplicity adjustment; metrics marked `inconclusive` (where the 95% paired bootstrap CI includes `0`) "
        "reflect insufficient sample power rather than proof of equivalence.",
        "",
        "## Power / Minimum Detectable Effect (MDE)",
    ]
    for label, n_sz in (("Overall test", 28), ("Book", 14), ("Web", 7), ("Unanswerable", 7)):
        mde = minimum_detectable_effect(n_sz)
        lines.append(f"- **{label}**: {mde['summary']}")

    lines.extend(["", "## Paired Variant Comparisons"])
    pairs = [("baseline", "hybrid"), ("hybrid", "graded"), ("graded", "agentic"), ("baseline", "agentic")]
    if "agentic" in data and "agentic_v2" in data:
        pairs.append(("agentic", "agentic_v2"))

    for va, vb in pairs:
        if va not in data or vb not in data:
            continue
        comps = compare_variants_paired(data[va], data[vb])
        lines.extend(
            [
                "",
                f"### {va} vs {vb}",
                "| Metric | n | Diff (B - A) | Paired 95% CI | McNemar Exact p | Label |",
                "| --- | ---: | ---: | --- | ---: | --- |",
            ]
        )
        for c in comps:
            lines.append(
                f"| {c['metric']} | {c['n']} | {c['diff']*100:+.1f} pp | "
                f"[{c['ci_low']*100:+.1f}, {c['ci_high']*100:+.1f}] pp | {c['mcnemar_p']:.4f} | {c['status']} |"
            )

    lines.extend(["", "## Cost & Latency Summary (Test Split)"])
    lines.append("| Variant | Mean Latency (s) | p95 Latency (s) | Mean Calls/Q | Mean Tokens/Q |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for var, payload in data.items():
        rows = payload["results"]
        lats = [float(r.get("latency_s", 0.0)) for r in rows]
        calls = [sum((r.get("calls_by_role") or {"generator": 1}).values()) for r in rows]
        toks = [int(r.get("prompt_tokens", 0)) + int(r.get("completion_tokens", 0)) for r in rows]
        lines.append(
            f"| {var} | {np.mean(lats):.2f} | {np.percentile(lats, 95):.2f} | {np.mean(calls):.2f} | {np.mean(toks):.0f} |"
        )

    lines.extend(["", "## Failure Taxonomy Counts (`evals/analysis/failures.csv`)"])
    for var, cnts in fail_counts.items():
        lines.append(f"- **{var}**: {cnts}")

    if audit_csv.exists():
        try:
            ag = compute_judge_agreement(audit_csv)
            w_ci = wilson_ci(ag["agreed"], ag["total"])
            ci_str = f"[{w_ci[0]*100:.1f}%, {w_ci[1]*100:.1f}%]" if w_ci else "n/a"
            lines.extend(
                [
                    "",
                    "## Judge Audit Reliability",
                    f"- Overall agreement: **{ag['agreement_rate']*100:.1f}%** ({ag['agreed']}/{ag['total']}, Wilson 95% CI {ci_str})",
                ]
            )
        except Exception:
            pass

    if charts:
        lines.extend(["", "## Charts"])
        for cp in charts:
            lines.append(f"![{cp.stem}](img/{cp.name})")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def main() -> int:
    """CLI entry point for offline S1 analysis."""
    parser = argparse.ArgumentParser(description="Generate VeriRAG statistical analysis from saved results")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_MD)
    args = parser.parse_args()
    out = generate_results_report(results_dir=args.results_dir, out_md=args.out)
    print(f"Wrote statistical report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
