"""Unit tests for `evals/spot_check_report.py` and `--confirm-from-report` (no LLM calls)."""

from __future__ import annotations

import csv
import json
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from evals.dataset import REVIEW_COLUMNS
from evals.review_cli import apply_spot_check_2
from evals.spot_check_cli import (
    CONFIRM_PHRASE,
    HUMAN_CHECK_REMINDER,
    build_spot_check_2_csv,
    confirm_from_report,
    run_spot_check,
)
from evals.spot_check_report import (
    check_book_row,
    check_false_premise,
    check_invented_concept,
    check_near_miss,
    generate_spot_check_report,
)

SPOT_COLS = [
    "id",
    "category",
    "question",
    "reference_answer",
    "evidence",
    "source_pages",
    "best_matching_snippet_if_any",
    "my_verdict",
    "my_note",
]


def test_invented_concept_token_splitting_and_cooccurrence() -> None:
    """Invented name drops generic words, checks variants, and flags <=200-char co-occurrences."""
    chunks_ok = [
        {"page_start": 10, "page_end": 11, "chapter": "1", "text": "Newton method is used here. " + ("x " * 150) + "Eulers worked on primes."},
    ]
    res_ok = check_invented_concept(
        {"id": "u5", "question": "What bound does the Euler-Newton Bound give?", "evidence": "[invented_concept]"},
        chunks_ok,
    )
    assert res_ok["proposed_verdict"] == "ok"
    assert res_ok["tokens"] == ["euler", "newton"]
    assert res_ok["token_hits"]["euler"] == 1
    assert res_ok["token_hits"]["newton"] == 1

    chunks_bad = [
        {"page_start": 20, "page_end": 21, "chapter": "8", "text": "Consider hyperbolic trellises for decoding."},
    ]
    res_bad = check_invented_concept(
        {"id": "u7", "question": "Describe the Hyperbolic Trellis State Machine.", "evidence": "[invented_concept]"},
        chunks_bad,
    )
    assert res_bad["proposed_verdict"] == "bad"
    assert len(res_bad["co_hits"]) == 1


def test_false_premise_proximity_and_assertion_detection() -> None:
    """False-premise rules surface proximity hits and flag assertions."""
    safe_chunks = [
        {"page_start": 30, "page_end": 31, "chapter": "4", "text": "Cyclic codes are a sub class of linear block codes, whereas convolutional codes use memory."},
        {"page_start": 32, "page_end": 33, "chapter": "1", "text": "For a deterministic source with probability 1, the entropy is zero."},
    ]
    r4_ok = check_false_premise(
        {"id": "u4", "question": "Why does the text assert that cyclic codes are a subset of convolutional codes?"},
        safe_chunks,
    )
    assert r4_ok["proposed_verdict"] == "ok"
    assert len(r4_ok["hits"]) >= 1

    r6_ok = check_false_premise(
        {"id": "u6", "question": "How does the book prove that entropy is always zero?"},
        safe_chunks,
    )
    assert r6_ok["proposed_verdict"] == "ok"
    assert len(r6_ok["hits"]) == 1

    bad_chunks = [
        {"page_start": 40, "page_end": 41, "chapter": "4", "text": "In fact, cyclic codes are a subset of convolutional codes."},
        {"page_start": 42, "page_end": 43, "chapter": "1", "text": "In general, entropy is always zero."},
    ]
    assert check_false_premise({"id": "u4", "question": "cyclic codes subset of convolutional codes?"}, bad_chunks)["proposed_verdict"] == "bad"
    assert check_false_premise({"id": "u6", "question": "entropy always zero?"}, bad_chunks)["proposed_verdict"] == "bad"


def test_near_miss_whole_book_search_ok_and_bad() -> None:
    """Near-miss detects matching parameters/complexity when stated, else passes with hits."""
    chunks_ok = [
        {"chunk_id": "c1", "page_start": 55, "page_end": 56, "chapter": "1", "text": "Fig. 1.10 shows a binary tree without numeric entropy."},
        {"chunk_id": "c2", "page_start": 115, "page_end": 116, "chapter": "2", "text": "Gaussian channel capacity for 4 kHz is 33,238 bits/s."},
    ]
    r18 = check_near_miss(
        {"id": "u18", "question": "What is the numerical H(X) in Figure 1.10?"},
        chunks_ok,
    )
    assert r18["proposed_verdict"] == "ok"
    assert len(r18["hits"]) >= 1

    r19 = check_near_miss(
        {"id": "u19", "question": "What is the channel capacity C for 1 MHz and 10 mW?"},
        chunks_ok,
    )
    assert r19["proposed_verdict"] == "ok"

    chunks_bad = [
        {"chunk_id": "c3", "page_start": 248, "page_end": 249, "chapter": "5", "text": "The Berlekamp-Massey algorithm has complexity O(v^2)."},
    ]
    r22 = check_near_miss(
        {"id": "u22", "question": "What is the O(v^k) complexity for Berlekamp-Massey?"},
        chunks_bad,
    )
    assert r22["proposed_verdict"] == "bad"


def test_book_checks_verbatim_terms_and_flags() -> None:
    """Book checks enforce verbatim overlapping chunk, ref terms/numbers, and question/length flags."""
    chunks = [
        {
            "chunk_id": "c1",
            "page_start": 45,
            "page_end": 46,
            "chapter": "1",
            "text": "Assuming each letter carries 1.25 bits, the “information” rate of an average speaker is 7.5 bits/second.",
        }
    ]
    row_ok = {
        "id": "b1",
        "question": "Based on 1.25 bits per letter, what is the speaker's information rate?",
        "reference_answer": "7.5 bits/second",
        "evidence": 'Assuming each letter carries 1.25 bits, the "information" rate of an average speaker is 7.5 bits/second.',
        "source_pages": "45-46",
    }
    assert check_book_row(row_ok, chunks)["proposed_verdict"] == "ok"

    row_bad_page = dict(row_ok, id="b_page", source_pages="99-100")
    res_page = check_book_row(row_bad_page, chunks)
    assert res_page["proposed_verdict"] == "bad"
    assert not res_page["verbatim_pass"]

    row_bad_term = dict(row_ok, id="b_term", reference_answer="99.9 megabits with Turbo boost")
    res_term = check_book_row(row_bad_term, chunks)
    assert res_term["proposed_verdict"] == "bad"
    assert "99.9" in res_term["missing_items"]

    row_bad_flag = dict(row_ok, id="b_flag", question="It shows what figure value in this chapter?")
    res_flag = check_book_row(row_bad_flag, chunks)
    assert res_flag["proposed_verdict"] == "bad"
    assert len(res_flag["flags"]) >= 2


def test_report_generation_and_confirm_from_report(tmp_path: Path) -> None:
    """Report skips decided rows without touching CSV; confirm-from-report applies & overrides."""
    spot_path = tmp_path / "spot_check.csv"
    chunks_path = tmp_path / "chunks.jsonl"
    report_path = tmp_path / "spot_check_report.md"

    chunks = [
        {
            "chunk_id": "c1",
            "page_start": 45,
            "page_end": 46,
            "chapter": "1",
            "text": "Assuming each letter carries 1.25 bits, the information rate is 7.5 bits/second.",
        }
    ]
    chunks_path.write_text(json.dumps(chunks[0]) + "\n", encoding="utf-8")

    rows = [
        {"id": "unans_001", "category": "unanswerable", "question": "Q1", "reference_answer": "REFUSE", "evidence": "[invented_concept]", "source_pages": "", "best_matching_snippet_if_any": "", "my_verdict": "ok", "my_note": "manual keep"},
        {"id": "unans_005", "category": "unanswerable", "question": "Euler-Newton Bound?", "reference_answer": "REFUSE", "evidence": "[invented_concept]", "source_pages": "", "best_matching_snippet_if_any": "", "my_verdict": "", "my_note": ""},
        {"id": "book_001", "category": "book", "question": "What is the information rate?", "reference_answer": "7.5 bits/second", "evidence": "Assuming each letter carries 1.25 bits, the information rate is 7.5 bits/second.", "source_pages": "45-46", "best_matching_snippet_if_any": "", "my_verdict": "", "my_note": ""},
        {"id": "book_bad", "category": "book", "question": "Look at this figure: what is the rate?", "reference_answer": "99 bits/second", "evidence": "Assuming each letter carries 1.25 bits, the information rate is 7.5 bits/second.", "source_pages": "45-46", "best_matching_snippet_if_any": "", "my_verdict": "", "my_note": ""},
    ]
    with spot_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SPOT_COLS)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    summary = generate_spot_check_report(
        spot_check_path=spot_path,
        chunks_path=chunks_path,
        report_path=report_path,
    )
    assert summary["decided_untouched"] == ["unans_001"]
    assert summary["counts"] == {"unanswerable": {"ok": 1, "bad": 0}, "book": {"ok": 1, "bad": 1}}

    # Verify spot_check.csv was NOT modified by report generation
    with spot_path.open("r", encoding="utf-8-sig", newline="") as fh:
        mid_rows = {r["id"]: r for r in csv.DictReader(fh)}
    assert mid_rows["unans_005"]["my_verdict"] == ""
    assert mid_rows["book_001"]["my_verdict"] == ""

    # Wrong confirmation phrase must refuse
    con = Console(file=StringIO(), force_terminal=False)
    with pytest.raises(ValueError, match="Confirmation phrase did not match"):
        confirm_from_report(
            csv_path=spot_path,
            report_path=report_path,
            input_fn=lambda _p="": "yes",
            console_obj=con,
        )

    # Exact phrase confirms proposed verdicts and flips override
    stats = confirm_from_report(
        csv_path=spot_path,
        report_path=report_path,
        override_ids=["book_001"],
        input_fn=lambda _p="": CONFIRM_PHRASE,
        console_obj=con,
    )
    assert stats == {"confirmed": 2, "overridden": 1, "untouched": 1}

    with spot_path.open("r", encoding="utf-8-sig", newline="") as fh:
        final_rows = {r["id"]: r for r in csv.DictReader(fh)}
    assert final_rows["unans_001"]["my_note"] == "manual keep"
    assert final_rows["unans_005"]["my_verdict"] == "ok"
    assert final_rows["unans_005"]["my_note"] == "report-confirmed"
    assert final_rows["book_001"]["my_verdict"] == "bad"
    assert final_rows["book_001"]["my_note"] == "report-overridden"
    assert final_rows["book_bad"]["my_verdict"] == "bad"
    assert final_rows["book_bad"]["my_note"] == "report-confirmed"


def test_spot_check_2_build_reminder_and_apply(tmp_path: Path) -> None:
    """spot_check_2 builds unseen kept book rows, displays reminder, and --apply-spot-check-2 updates dataset."""
    review_csv = tmp_path / "review.csv"
    meta_json = tmp_path / "drafts_meta.json"
    dataset_jsonl = tmp_path / "dataset.jsonl"
    chunks_path = tmp_path / "chunks.jsonl"
    spot1_csv = tmp_path / "spot_check.csv"
    spot2_csv = tmp_path / "spot_check_2.csv"
    review_meta_json = tmp_path / "review_meta.json"
    backup_dir = tmp_path / "backup"

    chunks = [
        {"chunk_id": "c1", "chapter": "1 Source Coding", "page_start": 45, "page_end": 46, "text": "Prefix text. Entropy measures uncertainty of symbols in bits. Suffix text."},
        {"chunk_id": "c2", "chapter": "3 Linear Block Codes", "page_start": 160, "page_end": 161, "text": "Hamming distance d* determines minimum distance of linear block codes."},
    ]
    chunks_path.write_text("\n".join(json.dumps(c) for c in chunks) + "\n", encoding="utf-8")
    meta_json.write_text(
        json.dumps(
            {
                "b1": {"chapter": "1 Source Coding", "chunk_id": "c1", "question_type": "definition"},
                "b2": {"chapter": "3 Linear Block Codes", "chunk_id": "c2", "question_type": "why_how"},
            }
        ),
        encoding="utf-8",
    )
    dataset_records = [
        {"id": "b1", "category": "book", "question": "Q1", "reference_answer": "A1", "evidence": "Entropy measures uncertainty of symbols in bits.", "source_pages": "45-46", "chunk_id": "c1", "chapter": "1 Source Coding", "split": "dev"},
        {"id": "b2", "category": "book", "question": "Q2", "reference_answer": "A2", "evidence": "Hamming distance d* determines minimum distance of linear block codes.", "source_pages": "160-161", "chunk_id": "c2", "chapter": "3 Linear Block Codes", "split": "test"},
        {"id": "w1", "category": "web", "question": "W1", "reference_answer": "AW", "evidence": "EW", "source_pages": "", "chunk_id": "", "chapter": "", "split": "test"},
    ]
    dataset_jsonl.write_text("\n".join(json.dumps(r) for r in dataset_records) + "\n", encoding="utf-8")

    with review_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=REVIEW_COLUMNS)
        w.writeheader()
        w.writerow({"id": "b1", "category": "book", "question": "Q1", "reference_answer": "A1", "evidence": "Entropy measures uncertainty of symbols in bits.", "source_pages": "45-46", "source_url": "", "general_knowledge_risk": "no", "review_status": "ok", "my_notes": "", "keep": "yes"})
        w.writerow({"id": "b2", "category": "book", "question": "Q2", "reference_answer": "A2", "evidence": "Hamming distance d* determines minimum distance of linear block codes.", "source_pages": "160-161", "source_url": "", "general_knowledge_risk": "no", "review_status": "ok", "my_notes": "", "keep": "yes"})
        w.writerow({"id": "w1", "category": "web", "question": "W1", "reference_answer": "AW", "evidence": "EW", "source_pages": "", "source_url": "https://nist.gov", "general_knowledge_risk": "", "review_status": "ok", "my_notes": "", "keep": "yes"})

    # b1 already seen in spot_check.csv; only b2 should enter spot_check_2.csv
    with spot1_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SPOT_COLS)
        w.writeheader()
        w.writerow({"id": "b1", "category": "book", "question": "Q1", "reference_answer": "A1", "evidence": "E1", "source_pages": "45-46", "best_matching_snippet_if_any": "", "my_verdict": "ok", "my_note": ""})

    review_meta_json.write_text(
        json.dumps({"book_first_spot_check_ok_rate": "13/15", "found_bad_after_confirm": ["book_059", "book_019"]}),
        encoding="utf-8",
    )

    n = build_spot_check_2_csv(
        dataset_jsonl_path=dataset_jsonl,
        spot_check_path=spot1_csv,
        chunks_path=chunks_path,
        out_path=spot2_csv,
    )
    assert n == 1

    buf = StringIO()
    con = Console(file=buf, force_terminal=False, width=160)
    # Incomplete verdict refuses --apply-spot-check-2
    with pytest.raises(ValueError, match="lack `my_verdict`"):
        apply_spot_check_2(
            csv_path=review_csv,
            spot_check_2_path=spot2_csv,
            dataset_jsonl_path=dataset_jsonl,
            meta_path=meta_json,
            review_meta_path=review_meta_json,
            backup_dir=backup_dir,
            console_obj=con,
        )

    # Interactive human check displays reminder & chunk context and records bad verdict
    cmds = iter(["b ambiguous"])
    counts = run_spot_check(
        csv_path=spot2_csv,
        chunks_path=chunks_path,
        input_fn=lambda _p="": next(cmds),
        console_obj=con,
    )
    rendered = buf.getvalue()
    assert HUMAN_CHECK_REMINDER in rendered
    assert "Hamming distance d*" in rendered
    assert counts["book"]["bad"] == 1

    res = apply_spot_check_2(
        csv_path=review_csv,
        spot_check_2_path=spot2_csv,
        dataset_jsonl_path=dataset_jsonl,
        meta_path=meta_json,
        review_meta_path=review_meta_json,
        backup_dir=backup_dir,
        console_obj=con,
    )
    assert res["second_spot_check"]["bad_ids"] == ["b2"]
    assert res["dataset_counts"]["book"] == 1
    meta_after = json.loads(review_meta_json.read_text(encoding="utf-8"))
    assert meta_after["book_first_spot_check_ok_rate"] == "13/15"
    assert meta_after["second_spot_check"]["bad"] == 1
