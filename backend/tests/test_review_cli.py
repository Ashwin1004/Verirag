"""Unit tests for `evals/review_cli.py` using temporary CSVs and synthetic chunks."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from rich.console import Console

from evals.dataset import REVIEW_COLUMNS
from evals.review_cli import (
    clean_url,
    get_web_warnings,
    order_review_indices,
    run_review,
    search_chunks_for_terms,
)


def test_clean_url_and_web_warnings() -> None:
    """clean_url strips tracking params and get_web_warnings flags drafts/ipd/non-auth domains."""
    assert clean_url("https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.ipd.pdf?ref=blog") == (
        "https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.ipd.pdf"
    )
    assert clean_url("https://www.ietf.org/doc?id=42&utm_source=x") == (
        "https://www.ietf.org/doc?id=42"
    )

    ipd_warns = get_web_warnings("https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.ipd.pdf")
    assert any("ipd" in w.lower() for w in ipd_warns)

    draft_warns = get_web_warnings("https://www.ietf.org/archive/id/draft-ietf-lamps-kyber-10.html")
    assert any("draft" in w.lower() for w in draft_warns)

    bad_dom = get_web_warnings("https://random-blog.example/post")
    assert any("Non-authoritative" in w for w in bad_dom)

    assert get_web_warnings("https://www.rfc-editor.org/info/rfc9964") == []


def test_order_review_indices_and_search_chunks() -> None:
    """Ordering puts web -> unanswerable -> book(no) -> book(yes), skipping decided rows."""
    rows = [
        {"id": "b_yes", "category": "book", "general_knowledge_risk": "yes", "review_status": "", "keep": ""},
        {"id": "b_done", "category": "book", "general_knowledge_risk": "no", "review_status": "ok", "keep": "yes"},
        {"id": "b_no", "category": "book", "general_knowledge_risk": "no", "review_status": "", "keep": ""},
        {"id": "u1", "category": "unanswerable", "general_knowledge_risk": "", "review_status": "", "keep": ""},
        {"id": "w1", "category": "web", "general_knowledge_risk": "", "review_status": "", "keep": ""},
    ]
    ordered_ids = [rows[i]["id"] for i in order_review_indices(rows)]
    assert ordered_ids == ["w1", "u1", "b_no", "b_yes"]

    chunks = [
        {"chapter": "1 Source Coding", "page_start": 55, "page_end": 56, "text": "Figure 1.10 shows the binary tree structure."},
        {"chapter": "4 Cyclic Codes", "page_start": 207, "page_end": 209, "text": "Table 4.6 lists ternary cyclic codes."},
    ]
    counts, matches = search_chunks_for_terms(
        "What is the entropy H(X) in Figure 1.10?", chunks
    )
    assert counts["Figure 1.10"] == 1
    assert len(matches) == 1
    assert "Figure 1.10" in matches[0]["snippet"]


def test_run_review_interactive_accept_reject_edit_undo_and_backup(tmp_path: Path) -> None:
    """Interactive loop supports o/n/e/u/q, autosaves utf-8-sig, and writes timestamped backup."""
    csv_path = tmp_path / "review.csv"
    chunks_path = tmp_path / "chunks.jsonl"
    meta_path = tmp_path / "drafts_meta.json"
    backup_dir = tmp_path / "review_backup"

    meta_path.write_text(
        json.dumps({"b1": {"chapter": "1 Source Coding"}}), encoding="utf-8"
    )
    chunks_path.write_text(
        json.dumps({"chapter": "1 Source Coding", "page_start": 10, "page_end": 11, "text": "Fig. 1.10 text"}) + "\n",
        encoding="utf-8",
    )

    sample_rows = [
        {"id": "w1", "category": "web", "question": "Q web?", "reference_answer": "A1", "evidence": "E1", "source_pages": "", "source_url": "https://www.rfc-editor.org/info/rfc9964?ref=track", "general_knowledge_risk": "", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "u1", "category": "unanswerable", "question": "What is in Fig. 1.10?", "reference_answer": "REFUSE", "evidence": "[near_miss] test", "source_pages": "", "source_url": "", "general_knowledge_risk": "", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "b1", "category": "book", "question": "Q book?", "reference_answer": "A3", "evidence": "E3", "source_pages": "10-11", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": ""},
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=REVIEW_COLUMNS)
        w.writeheader()
        for r in sample_rows:
            w.writerow(r)

    # Sequence: accept w1 with note -> undo -> reject w1 -> edit u1 & accept -> skip b1 -> quit
    commands = iter(
        [
            "o clean rfc",
            "u",
            "n dup",
            "e",
            "Edited Fig. 1.10 question?",
            "",
            "o",
            "s",
            "?",
            "q",
        ]
    )
    con = Console(file=open(tmp_path / "out.txt", "w", encoding="utf-8"), force_terminal=False)
    counts = run_review(
        csv_path=csv_path,
        meta_path=meta_path,
        chunks_path=chunks_path,
        backup_dir=backup_dir,
        input_fn=lambda _prompt: next(commands),
        console_obj=con,
    )
    con.file.close()

    assert counts["web"]["rejected"] == 1
    assert counts["unanswerable"]["accepted"] == 1
    assert counts["book"]["undecided"] == 1

    # Verify saved CSV stripped ?ref=track, kept edited question, and wrote backup.
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        saved = {r["id"]: r for r in csv.DictReader(fh)}
    assert saved["w1"]["source_url"] == "https://www.rfc-editor.org/info/rfc9964"
    assert saved["w1"]["keep"] == "no"
    assert saved["u1"]["question"] == "Edited Fig. 1.10 question?"
    assert saved["u1"]["keep"] == "yes"
    assert saved["b1"]["keep"] == ""
    assert len(list(backup_dir.glob("review_*.csv"))) == 1
