"""Unit tests for S1 statistical utilities and offline failure/report analysis."""

from __future__ import annotations

import json
from pathlib import Path

from evals.analysis.report import classify_failure, generate_results_report
from evals.analysis.stats import (
    bootstrap_ci,
    mcnemar_exact,
    minimum_detectable_effect,
    paired_bootstrap_diff,
    wilson_ci,
)


def test_paired_bootstrap_mcnemar_wilson_and_mde() -> None:
    """Verify paired bootstrap CI, exact McNemar p-value, Wilson CI, and MDE calculation."""
    a = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    b = [1, 1, 1, 1, 1, 1, 1, 0, 1, 1]

    diff = paired_bootstrap_diff(a, b, n=2000, seed=42)
    assert diff["status"] == "supported"
    assert diff["ci_low"] > 0.0

    mc = mcnemar_exact(a, b)
    assert mc["n_01_b_only"] == 7 and mc["n_10_a_only"] == 0
    assert mc["p_value"] < 0.02

    w = wilson_ci(18, 20)
    assert w is not None and 0.68 < w[0] < 0.90 < w[1] <= 1.0

    b_ci = bootstrap_ci(b, n=1000, seed=42)
    assert b_ci is not None and b_ci[0] <= 0.9 <= b_ci[1]

    mde = minimum_detectable_effect(14, n_sim=200)
    assert mde["n"] == 14 and mde["mde_points"] >= 20


def test_failure_taxonomy_and_offline_report(tmp_path: Path) -> None:
    """classify_failure and generate_results_report run offline on synthetic result JSONs."""
    assert classify_failure({"category": "unanswerable", "refused": 0, "correct": 0}) == "answered_unanswerable"
    assert classify_failure({"category": "book", "refused": 1, "correct": 0}) == "wrong_refusal"
    assert classify_failure({"category": "book", "refused": 0, "correct": 0, "retrieval_hit": 0}) == "retrieval_miss"
    assert classify_failure({
        "category": "book",
        "refused": 0,
        "correct": 0,
        "retrieval_hit": 1,
        "trace": [{"node": "grade", "decision": "sufficient=False"}],
    }) == "grader_too_strict"

    res_dir = tmp_path / "results"
    res_dir.mkdir()
    for var, acc in (("baseline", [1, 0, 0, 1]), ("hybrid", [1, 1, 0, 1]), ("graded", [1, 1, 1, 1]), ("agentic", [1, 1, 1, 1])):
        rows = [
            {
                "id": f"q{i}",
                "split": "test",
                "category": "book" if i < 2 else ("web" if i == 2 else "unanswerable"),
                "correct": acc[i],
                "faithful": 1,
                "refused": 1 if i == 3 else 0,
                "retrieval_hit": 1,
                "citation_compliant": 1,
                "latency_s": 0.4,
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "calls_by_role": {"generator": 1},
                "route": "documents",
            }
            for i in range(4)
        ]
        (res_dir / f"{var}_test_20261222.json").write_text(
            json.dumps({"variant": var, "split": "test", "smoke_test": False, "results": rows}),
            encoding="utf-8",
        )

    out_md = tmp_path / "RESULTS.md"
    generate_results_report(
        results_dir=res_dir,
        out_md=out_md,
        failures_csv=tmp_path / "failures.csv",
        img_dir=tmp_path / "img",
        audit_csv=tmp_path / "missing_audit.csv",
    )
    txt = out_md.read_text(encoding="utf-8")
    assert "Paired Variant Comparisons" in txt
    assert (tmp_path / "img" / "ablation_bars.png").exists()
    assert (tmp_path / "failures.csv").exists()
