"""Unit tests for evaluation metrics, retrieval hit rate, and review CSV importer."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from evals.dataset import REVIEW_COLUMNS, import_review_csv, load_eval_dataset
from evals.judge_agreement import compute_judge_agreement
from evals.metrics import (
    JudgeOutput,
    bootstrap_ci,
    compute_citation_compliance,
    compute_retrieval_hit_rate,
    evaluate_question,
    summarize_results,
)
from evals.run_eval import write_summary_markdown


def test_retrieval_hit_rate_page_overlap_and_evidence() -> None:
    """Retrieval hit rate checks page overlap and evidence fallback for 'book' rows only."""
    book_row = {
        "id": "book_001",
        "category": "book",
        "page_start": 44,
        "page_end": 45,
        "source_pages": "44-45",
        "evidence": "H(X) is called the entropy.",
    }
    web_row = {"id": "web_001", "category": "web", "evidence": "FIPS 203"}

    assert compute_retrieval_hit_rate(web_row, [{"page_start": 44, "page_end": 45, "text": "x"}]) is None

    # Overlap match
    assert compute_retrieval_hit_rate(book_row, [{"page_start": 45, "page_end": 46, "text": "other"}]) == 1
    # Evidence text fallback even when page range differs
    assert (
        compute_retrieval_hit_rate(
            book_row,
            [{"page_start": 88, "page_end": 88, "text": "In summary, H(X) is called the entropy."}],
        )
        == 1
    )
    # Complete miss
    assert compute_retrieval_hit_rate(book_row, [{"page_start": 10, "page_end": 12, "text": "unrelated"}]) == 0


def test_citation_compliance_regex() -> None:
    """Citation compliance validates [n] markers against retrieved source count."""
    sources = [{"text": "a"}, {"text": "b"}]
    assert compute_citation_compliance("Entropy measures disorder [1].", sources) == 1
    assert compute_citation_compliance("Combined [2, 1].", sources) == 1
    assert compute_citation_compliance("Out of range [5].", sources) == 0
    assert compute_citation_compliance("No markers here.", sources) == 0


def test_metrics_and_summary_with_fake_judge() -> None:
    """evaluate_question and summarize_results aggregate category & overall stats with fake judge."""
    rows = [
        {"id": "b1", "category": "book", "question": "Q1", "reference_answer": "A1", "page_start": 10, "page_end": 10, "evidence": "fact one"},
        {"id": "w1", "category": "web", "question": "Q2", "reference_answer": "A2"},
        {"id": "u1", "category": "unanswerable", "question": "Q3", "reference_answer": "REFUSE"},
    ]
    fake_verdicts = [
        (JudgeOutput(correct=1, correct_reason="ok", faithful=1, faithful_reason="ok", refused=0, refusal_reason="answered"), 100, 20, 0.2),
        (JudgeOutput(correct=0, correct_reason="wrong", faithful=0, faithful_reason="ungrounded", refused=1, refusal_reason="declined"), 100, 20, 0.2),
        (JudgeOutput(correct=1, correct_reason="refused properly", faithful=1, faithful_reason="ok", refused=1, refusal_reason="refused"), 100, 20, 0.2),
    ]

    results = []
    with patch("evals.metrics.judge_answer", side_effect=fake_verdicts):
        results.append(evaluate_question(rows[0], {"answer": "A1 [1]", "retrieved_chunks": [{"page_start": 10, "page_end": 10, "text": "fact one"}], "prompt_tokens": 500, "completion_tokens": 50, "latency_s": 1.0}))
        results.append(evaluate_question(rows[1], {"answer": "Cannot answer.", "retrieved_chunks": [{"page_start": 5, "page_end": 5, "text": "noise"}], "prompt_tokens": 500, "completion_tokens": 20, "latency_s": 1.0}))
        results.append(evaluate_question(rows[2], {"answer": "Not found.", "retrieved_chunks": [{"page_start": 1, "page_end": 1, "text": "noise"}], "prompt_tokens": 500, "completion_tokens": 20, "latency_s": 1.0}))

    summary = summarize_results(results)
    assert summary["overall"]["n"] == 3
    assert summary["book"]["retrieval_hit_rate"] == 1.0
    assert summary["book"]["answer_correctness"] == 1.0
    assert summary["web"]["false_refusal_rate"] == 1.0
    assert summary["unanswerable"]["refusal_accuracy"] == 1.0
    assert pytest.approx(summary["overall"]["false_refusal_rate"]) == 0.5  # 1 false refusal out of 2 answerable


def test_review_importer_refuses_unreviewed_and_builds_dataset(tmp_path: Path) -> None:
    """import_review_csv refuses unreviewed rows, assigns stratified 30/70 split, and loads by split."""
    csv_path = tmp_path / "review.csv"
    out_path = tmp_path / "dataset.jsonl"
    meta_path = tmp_path / "drafts_meta.json"
    meta_path.write_text(
        json.dumps({"b1": {"chapter": "1 Intro", "chunk_id": "c1", "page_start": 44, "page_end": 45}}),
        encoding="utf-8",
    )

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=REVIEW_COLUMNS)
        w.writeheader()
        w.writerow({"id": "b1", "category": "book", "question": "Q1", "reference_answer": "A1", "evidence": "E1", "source_pages": "44-45", "source_url": "", "general_knowledge_risk": "no", "review_status": "ok", "my_notes": "", "keep": "yes"})
        w.writerow({"id": "w1", "category": "web", "question": "Q2", "reference_answer": "A2", "evidence": "E2", "source_pages": "", "source_url": "https://nist.gov/x", "general_knowledge_risk": "", "review_status": "", "my_notes": "", "keep": ""})

    with pytest.raises(ValueError, match="unreviewed"):
        import_review_csv(csv_path, out_path, meta_path)
    assert not out_path.exists()

    # Create 10 reviewed rows (6 book, 2 web, 2 unanswerable; plus 1 rejected web row).
    rows = [
        {"id": f"b{i}", "category": "book", "question": f"QB{i}", "reference_answer": "A", "evidence": "E", "source_pages": "44-45", "source_url": "", "general_knowledge_risk": "no", "review_status": "ok", "my_notes": "", "keep": "yes"}
        for i in range(1, 7)
    ] + [
        {"id": f"w{i}", "category": "web", "question": f"QW{i}", "reference_answer": "A", "evidence": "E", "source_pages": "", "source_url": "https://nist.gov/x", "general_knowledge_risk": "", "review_status": "ok", "my_notes": "", "keep": "yes"}
        for i in range(1, 3)
    ] + [
        {"id": "w_drop", "category": "web", "question": "Drop", "reference_answer": "A", "evidence": "E", "source_pages": "", "source_url": "https://nist.gov/y", "general_knowledge_risk": "", "review_status": "ok", "my_notes": "dup", "keep": "no"},
        {"id": "u1", "category": "unanswerable", "question": "QU1", "reference_answer": "REFUSE", "evidence": "invented", "source_pages": "", "source_url": "", "general_knowledge_risk": "", "review_status": "ok", "my_notes": "", "keep": "yes"},
        {"id": "u2", "category": "unanswerable", "question": "QU2", "reference_answer": "REFUSE", "evidence": "near_miss", "source_pages": "", "source_url": "", "general_knowledge_risk": "", "review_status": "ok", "my_notes": "", "keep": "yes"},
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=REVIEW_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    counts = import_review_csv(csv_path, out_path, meta_path)
    assert counts["book"] == 6
    assert counts["web"] == 2
    assert counts["unanswerable"] == 2
    assert counts["total"] == 10
    assert counts["dev"] + counts["test"] == 10
    assert counts["dev"] >= 3 and counts["test"] >= 5

    dev_rows = load_eval_dataset(allow_unreviewed=False, split="dev", dataset_jsonl_path=out_path)
    test_rows = load_eval_dataset(allow_unreviewed=False, split="test", dataset_jsonl_path=out_path)
    all_rows = load_eval_dataset(allow_unreviewed=False, split="all", dataset_jsonl_path=out_path)
    assert len(all_rows) == 10
    assert len(dev_rows) == counts["dev"]
    assert len(test_rows) == counts["test"]
    assert {r["id"] for r in dev_rows}.isdisjoint({r["id"] for r in test_rows})
    assert all_rows[0]["chapter"] == "1 Intro"


def test_write_summary_markdown(tmp_path: Path) -> None:
    """write_summary_markdown creates a readable Markdown table."""
    summary_path = tmp_path / "summary.md"
    fake_sum = {
        "overall": {"n": 10, "answer_correctness": 0.8, "faithfulness": 0.9, "false_refusal_rate": 0.1, "false_refusal_n": 8, "citation_compliance": 0.7, "avg_latency_s": 2.5, "avg_prompt_tokens": 3000, "avg_completion_tokens": 120, "avg_cost_usd": 0.0005},
        "book": {"n": 6, "retrieval_hit_rate": 0.833, "retrieval_n": 6, "answer_correctness": 0.833, "faithfulness": 0.833, "false_refusal_rate": 0.0, "false_refusal_n": 6, "citation_compliance": 0.833},
        "web": {"n": 2, "answer_correctness": 0.5, "faithfulness": 1.0, "false_refusal_rate": 0.5, "false_refusal_n": 2},
        "unanswerable": {"n": 2, "answer_correctness": 1.0, "faithfulness": 1.0, "refusal_accuracy": 1.0, "refusal_n": 2},
    }
    write_summary_markdown({"baseline": fake_sum}, summary_path=summary_path)
    text = summary_path.read_text(encoding="utf-8")
    assert "| Metric | baseline |" in text
    assert "83.3% (n=6)" in text


def test_bootstrap_ci_and_judge_agreement(tmp_path: Path) -> None:
    """bootstrap_ci computes valid bounds and compute_judge_agreement checks filled CSVs."""
    ci = bootstrap_ci([1, 1, 1, 0, 1, 0, 1, 1, 0, 1])
    assert ci is not None
    lo, hi = ci
    assert 0.0 <= lo <= 0.7 <= hi <= 1.0

    audit_csv = tmp_path / "judge_audit.csv"
    with audit_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["id", "category", "judge_correct", "judge_correct_reason", "question", "my_verdict"],
        )
        w.writeheader()
        w.writerow({"id": "b1", "category": "book", "judge_correct": "1", "judge_correct_reason": "ok", "question": "Q1", "my_verdict": "1"})
        w.writerow({"id": "w1", "category": "web", "judge_correct": "0", "judge_correct_reason": "missed", "question": "Q2", "my_verdict": "1"})

    stats = compute_judge_agreement(audit_csv)
    assert stats["total"] == 2
    assert stats["agreed"] == 1
    assert stats["agreement_rate"] == 0.5
