"""Unit tests for deterministic triage and spot-check apply gate (no LLM calls)."""

from __future__ import annotations

import csv
import json
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from evals.dataset import REVIEW_COLUMNS
from evals.review_cli import apply_proposals
from evals.spot_check_cli import run_spot_check, search_whole_book_text
from evals.triage import run_triage, search_whole_book_for_near_miss


def _fake_embedder(texts: list[str]) -> list[list[float]]:
    """Deterministic fake embedder: near-identical strings get cosine >= 0.99, others orthogonal."""
    vecs: list[list[float]] = []
    for txt in texts:
        low = txt.lower()
        if "duplicate entropy question" in low:
            vecs.append([1.0, 0.0, 0.0, 0.0])
        elif "hamming" in low:
            vecs.append([0.0, 1.0, 0.0, 0.0])
        elif "cyclic" in low:
            vecs.append([0.0, 0.0, 1.0, 0.0])
        else:
            # Distinct hash-based vector
            h = sum(ord(c) for c in low)
            vecs.append([float((h % 7) + 1), float((h % 5) + 1), float((h % 11) + 1), 1.0])
    return vecs


def test_triage_rules_preserve_decided_and_apply_filters(tmp_path: Path) -> None:
    """Triage preserves decided rows, filters bad book/unans rows, and writes spot_check + report."""
    csv_path = tmp_path / "review.csv"
    meta_path = tmp_path / "drafts_meta.json"
    chunks_path = tmp_path / "chunks.jsonl"
    backup_dir = tmp_path / "backup"
    report_path = tmp_path / "triage_report.md"
    spot_path = tmp_path / "spot_check.csv"

    chunks = [
        {"chunk_id": "c1", "chapter": "1 Source Coding", "page_start": 39, "page_end": 40, "math_heavy": False, "low_quality": False, "text": "Shannon entropy H(X) measures average self-information. Fig. 1.10 shows a binary tree for codeword lengths."},
        {"chunk_id": "c2", "chapter": "3 Linear Block Codes", "page_start": 160, "page_end": 161, "math_heavy": False, "low_quality": False, "text": "Hamming distance d* determines error correction capability of a linear block code with minimum weight 3."},
        {"chunk_id": "c3", "chapter": "4 Cyclic Codes", "page_start": 200, "page_end": 201, "math_heavy": True, "low_quality": False, "text": "g(x) = x^3 + x + 1."},
    ]
    chunks_path.write_text("\n".join(json.dumps(c) for c in chunks) + "\n", encoding="utf-8")

    meta = {
        "b_good1": {"chapter": "1 Source Coding", "chunk_id": "c1", "question_type": "definition"},
        "b_dup": {"chapter": "1 Source Coding", "chunk_id": "c1", "question_type": "definition"},
        "b_vis": {"chapter": "1 Source Coding", "chunk_id": "c1", "question_type": "factual_lookup"},
        "b_short_ev": {"chapter": "1 Source Coding", "chunk_id": "c1", "question_type": "factual_lookup"},
        "b_math": {"chapter": "4 Cyclic Codes", "chunk_id": "c3", "question_type": "numeric_detail"},
        "b_missing_num": {"chapter": "3 Linear Block Codes", "chunk_id": "c2", "question_type": "numeric_detail"},
        "b_good2": {"chapter": "3 Linear Block Codes", "chunk_id": "c2", "question_type": "why_how"},
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    rows = [
        {"id": "web_done", "category": "web", "question": "Q", "reference_answer": "A", "evidence": "E", "source_pages": "", "source_url": "https://nist.gov", "general_knowledge_risk": "", "review_status": "ok", "my_notes": "user kept", "keep": "yes"},
        {"id": "web_extra", "category": "web", "question": "Extra web", "reference_answer": "A", "evidence": "E", "source_pages": "", "source_url": "https://nist.gov", "general_knowledge_risk": "", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "u_inv", "category": "unanswerable", "question": "Explain the Zeta-17 Lattice Cipher.", "reference_answer": "REFUSE", "evidence": "[invented_concept] fictional", "source_pages": "", "source_url": "", "general_knowledge_risk": "", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "u_fp", "category": "unanswerable", "question": "Why does the book say entropy is negative?", "reference_answer": "REFUSE", "evidence": "[false_premise] false", "source_pages": "", "source_url": "", "general_knowledge_risk": "", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "u_nm", "category": "unanswerable", "question": "What is the numerical H(X) value in Figure 1.10?", "reference_answer": "REFUSE", "evidence": "[near_miss] Ctrl+F 'H(X) = 1.5'", "source_pages": "39-40", "source_url": "", "general_knowledge_risk": "", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "unans_020", "category": "unanswerable", "question": "Excluded", "reference_answer": "REFUSE", "evidence": "[near_miss] VERIFY_PROBE_FOUND_IN_BOOK", "source_pages": "160", "source_url": "", "general_knowledge_risk": "", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "b_good1", "category": "book", "question": "Duplicate entropy question one?", "reference_answer": "average self-information", "evidence": "Shannon entropy H(X) measures average self-information.", "source_pages": "39-40", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "b_dup", "category": "book", "question": "Duplicate entropy question two?", "reference_answer": "average self-information", "evidence": "Shannon entropy H(X) measures average self-information.", "source_pages": "39-40", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "b_vis", "category": "book", "question": "What does Figure 1.10 show?", "reference_answer": "binary tree", "evidence": "Fig. 1.10 shows a binary tree for codeword lengths.", "source_pages": "39-40", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "b_short_ev", "category": "book", "question": "Short evidence?", "reference_answer": "yes", "evidence": "Too short", "source_pages": "39-40", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "b_math", "category": "book", "question": "Math heavy?", "reference_answer": "g(x)", "evidence": "g(x) = x^3 + x + 1 is the generator polynomial.", "source_pages": "200-201", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "b_missing_num", "category": "book", "question": "Missing number?", "reference_answer": "99 bits", "evidence": "Hamming distance d* determines error correction capability of a linear block code.", "source_pages": "160-161", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "b_good2", "category": "book", "question": "How does Hamming distance determine error correction?", "reference_answer": "minimum weight 3", "evidence": "Hamming distance d* determines error correction capability of a linear block code with minimum weight 3.", "source_pages": "160-161", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": ""},
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=REVIEW_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    summary = run_triage(
        csv_path=csv_path,
        meta_path=meta_path,
        chunks_path=chunks_path,
        backup_dir=backup_dir,
        report_path=report_path,
        spot_check_path=spot_path,
        book_target=10,
        spot_book_sample=15,
        embed_fn=_fake_embedder,
    )

    assert len(list(backup_dir.glob("review_*.csv"))) == 1
    assert report_path.exists()
    assert spot_path.exists()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        out = {r["id"]: r for r in csv.DictReader(fh)}

    # Already decided row untouched
    assert out["web_done"]["review_status"] == "ok"
    assert out["web_done"]["keep"] == "yes"
    assert out["web_done"]["proposed_decision"] == ""

    # Undecided web rejected
    assert out["web_extra"]["proposed_decision"] == "reject"
    assert out["web_extra"]["proposed_reason"] == "web target reached"

    # Unanswerable rules
    assert out["u_inv"]["proposed_decision"] == "accept"
    assert out["u_fp"]["proposed_decision"] == "accept"
    assert out["u_nm"]["proposed_decision"] == "accept"
    assert out["unans_020"]["proposed_decision"] == "reject"

    # Book filters
    assert out["b_good1"]["proposed_decision"] == "accept"
    assert out["b_good2"]["proposed_decision"] == "accept"
    assert out["b_dup"]["proposed_decision"] == "reject"
    assert out["b_vis"]["proposed_decision"] == "reject"
    assert out["b_short_ev"]["proposed_decision"] == "reject"
    assert out["b_math"]["proposed_decision"] == "reject"
    assert out["b_missing_num"]["proposed_decision"] == "reject"
    assert "Fig. 1.10" in summary["near_miss_reports"][0]["hits"][0]["snippet_300"]


def test_apply_proposals_gate_and_bad_row_rejection(tmp_path: Path) -> None:
    """--apply-proposals refuses incomplete/failing spot checks and rejects bad rows when passing."""
    csv_path = tmp_path / "review.csv"
    spot_path = tmp_path / "spot_check.csv"
    meta_out_path = tmp_path / "review_meta.json"
    backup_dir = tmp_path / "backup"

    fieldnames = REVIEW_COLUMNS + ["proposed_decision", "proposed_reason", "confidence"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for i in range(1, 11):
            w.writerow({"id": f"b{i}", "category": "book", "question": f"Q{i}", "reference_answer": "A", "evidence": "E", "source_pages": "40", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": "", "proposed_decision": "accept", "proposed_reason": "ok", "confidence": "high"})
        w.writerow({"id": "b_extra", "category": "book", "question": "Extra Q", "reference_answer": "A", "evidence": "E", "source_pages": "40", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": "", "proposed_decision": "reject", "proposed_reason": "Chapter quota filled (1 Source Coding)", "confidence": "medium"})
        w.writerow({"id": "u1", "category": "unanswerable", "question": "U1", "reference_answer": "REFUSE", "evidence": "E", "source_pages": "", "source_url": "", "general_knowledge_risk": "", "review_status": "", "my_notes": "", "keep": "", "proposed_decision": "accept", "proposed_reason": "ok", "confidence": "high"})

    spot_cols = ["id", "category", "question", "reference_answer", "evidence", "source_pages", "best_matching_snippet_if_any", "my_verdict", "my_note"]
    # Missing my_verdict -> refuses
    with spot_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=spot_cols)
        w.writeheader()
        w.writerow({"id": "b1", "category": "book", "question": "Q1", "my_verdict": ""})
    with pytest.raises(ValueError, match="lack `my_verdict`"):
        apply_proposals(csv_path=csv_path, spot_check_path=spot_path, review_meta_path=meta_out_path, backup_dir=backup_dir)

    # Unanswerable marked bad -> refuses (< 100%)
    with spot_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=spot_cols)
        w.writeheader()
        for i in range(1, 16):
            w.writerow({"id": f"b{i}", "category": "book", "question": f"Q{i}", "my_verdict": "ok"})
        w.writerow({"id": "u1", "category": "unanswerable", "question": "U1", "my_verdict": "bad"})
    with pytest.raises(ValueError, match="Spot-check gate failed"):
        apply_proposals(csv_path=csv_path, spot_check_path=spot_path, review_meta_path=meta_out_path, backup_dir=backup_dir)

    # 13/15 book ok -> refuses (< 14/15)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for i in range(1, 16):
            w.writerow({"id": f"b{i}", "category": "book", "question": f"Q{i}", "reference_answer": "A", "evidence": "E", "source_pages": "40", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": "", "proposed_decision": "accept", "proposed_reason": "ok", "confidence": "high"})
        w.writerow({"id": "b_extra", "category": "book", "question": "Extra Q", "reference_answer": "A", "evidence": "E", "source_pages": "40", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": "", "proposed_decision": "reject", "proposed_reason": "Chapter quota filled (1 Source Coding)", "confidence": "medium"})
        w.writerow({"id": "u1", "category": "unanswerable", "question": "U1", "reference_answer": "REFUSE", "evidence": "E", "source_pages": "", "source_url": "", "general_knowledge_risk": "", "review_status": "", "my_notes": "", "keep": "", "proposed_decision": "accept", "proposed_reason": "ok", "confidence": "high"})

    with spot_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=spot_cols)
        w.writeheader()
        for i in range(1, 14):
            w.writerow({"id": f"b{i}", "category": "book", "question": f"Q{i}", "my_verdict": "ok"})
        w.writerow({"id": "b14", "category": "book", "question": "Q14", "my_verdict": "bad"})
        w.writerow({"id": "b15", "category": "book", "question": "Q15", "my_verdict": "bad"})
        w.writerow({"id": "u1", "category": "unanswerable", "question": "U1", "my_verdict": "ok"})
    with pytest.raises(ValueError, match="Spot-check gate failed"):
        apply_proposals(csv_path=csv_path, spot_check_path=spot_path, review_meta_path=meta_out_path, backup_dir=backup_dir)

    # 14/15 book ok + 1/1 unanswerable ok -> passes, b15 rejected!
    with spot_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=spot_cols)
        w.writeheader()
        for i in range(1, 15):
            w.writerow({"id": f"b{i}", "category": "book", "question": f"Q{i}", "my_verdict": "ok"})
        w.writerow({"id": "b15", "category": "book", "question": "Q15", "my_verdict": "bad"})
        w.writerow({"id": "u1", "category": "unanswerable", "question": "U1", "my_verdict": "ok"})

    res = apply_proposals(csv_path=csv_path, spot_check_path=spot_path, review_meta_path=meta_out_path, backup_dir=backup_dir)
    assert res["book_ok"] == 14 and res["book_checked"] == 15
    assert res["bad_rejected_ids"] == ["b15"]
    assert meta_out_path.exists()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        applied_rows = {r["id"]: r for r in csv.DictReader(fh)}
    assert applied_rows["b1"]["review_status"] == "ok"
    assert applied_rows["b1"]["keep"] == "yes"
    assert applied_rows["b1"]["my_notes"] == "auto-triaged + spot-checked"
    assert applied_rows["b15"]["keep"] == "no"
    assert applied_rows["b_extra"]["keep"] == "no"


def test_tightened_book_rules_and_whole_book_near_miss(tmp_path: Path) -> None:
    """New book rules reject GK/compute/unsupported/comparison/unanchored/example rows, and near-miss checks whole book."""
    csv_path = tmp_path / "review.csv"
    meta_path = tmp_path / "drafts_meta.json"
    chunks_path = tmp_path / "chunks.jsonl"
    backup_dir = tmp_path / "backup"
    report_path = tmp_path / "triage_report.md"
    spot_path = tmp_path / "spot_check.csv"

    chunks = [
        {"chunk_id": "c1", "chapter": "7 Convolutional Codes", "page_start": 304, "page_end": 305, "math_heavy": False, "low_quality": False, "text": "Fig. 7.5 shows a rate-1/2 convolutional encoder with shift registers."},
        {"chunk_id": "c2", "chapter": "7 Convolutional Codes", "page_start": 318, "page_end": 319, "math_heavy": False, "low_quality": False, "text": "The free Hamming distance dfree for this code is 5 in Example 7.13."},
        {"chunk_id": "c3", "chapter": "2 Channel Coding", "page_start": 100, "page_end": 101, "math_heavy": False, "low_quality": False, "text": "Polarization transforms noisy channels into extremal bit channels with zero error asymptotically."},
    ]
    chunks_path.write_text("\n".join(json.dumps(c) for c in chunks) + "\n", encoding="utf-8")

    # Whole-book near-miss helper catches dfree = 5 on pp.318-319
    hits, answered = search_whole_book_for_near_miss(
        "What is the specific value of the free distance (dfree) for the convolutional encoder shown in Fig. 7.5?",
        chunks,
    )
    assert len(hits) >= 2
    assert any("5" in a for a in answered)

    meta = {
        f"b_{k}": {"chapter": "2 Channel Coding", "chunk_id": "c3", "question_type": "why_how"}
        for k in ("gk", "comp", "unsup", "cmp_side", "unanch", "which_ex", "ok")
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    long_ev = "Polarization transforms noisy channels into extremal bit channels with zero error asymptotically."
    rows = [
        {"id": "u_dfree", "category": "unanswerable", "question": "What is the specific value of the free distance (dfree) for the convolutional encoder shown in Fig. 7.5?", "reference_answer": "REFUSE", "evidence": "[near_miss] dfree", "source_pages": "304-305", "source_url": "", "general_knowledge_risk": "", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "b_gk", "category": "book", "question": "What does polarization do?", "reference_answer": "extremal bit channels", "evidence": long_ev, "source_pages": "100-101", "source_url": "", "general_knowledge_risk": "yes", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "b_comp", "category": "book", "question": "Calculate the extremal bit rate?", "reference_answer": "zero error", "evidence": long_ev, "source_pages": "100-101", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "b_unsup", "category": "book", "question": "Why use polarization?", "reference_answer": "Polarization guarantees 12 dB turbo decoding throughput gain.", "evidence": long_ev, "source_pages": "100-101", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "b_cmp_side", "category": "book", "question": "How does polarization differ from LDPC codes?", "reference_answer": "extremal bit channels", "evidence": long_ev, "source_pages": "100-101", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "b_unanch", "category": "book", "question": "Why does polarization yield a performance gain?", "reference_answer": "extremal bit channels", "evidence": long_ev, "source_pages": "100-101", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "b_which_ex", "category": "book", "question": "Which specific standard is cited for polarization?", "reference_answer": "extremal bit channels", "evidence": long_ev, "source_pages": "100-101", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": ""},
        {"id": "b_ok", "category": "book", "question": "What outcome does polarization achieve on noisy channels?", "reference_answer": "extremal bit channels with zero error", "evidence": long_ev, "source_pages": "100-101", "source_url": "", "general_knowledge_risk": "no", "review_status": "", "my_notes": "", "keep": ""},
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=REVIEW_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    summary = run_triage(
        csv_path=csv_path,
        meta_path=meta_path,
        chunks_path=chunks_path,
        backup_dir=backup_dir,
        report_path=report_path,
        spot_check_path=spot_path,
        book_target=35,
        spot_book_sample=15,
        embed_fn=_fake_embedder,
    )

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        out = {r["id"]: r for r in csv.DictReader(fh)}

    assert out["u_dfree"]["proposed_decision"] == "reject"
    assert out["b_gk"]["proposed_decision"] == "reject"
    assert out["b_comp"]["proposed_decision"] == "reject"
    assert out["b_unsup"]["proposed_decision"] == "reject"
    assert out["b_cmp_side"]["proposed_decision"] == "reject"
    assert out["b_unanch"]["proposed_decision"] == "reject"
    assert out["b_which_ex"]["proposed_decision"] == "reject"
    assert out["b_ok"]["proposed_decision"] == "accept"
    assert summary["rule_rejections"]


def test_spot_check_cli_workflow_and_search(tmp_path: Path) -> None:
    """spot_check_cli handles o, b, u, s, f <text>, q, and resumes undecided rows."""
    spot_path = tmp_path / "spot_check.csv"
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(
        json.dumps(
            {
                "chunk_id": "c1",
                "chapter": "7 Convolutional Codes",
                "page_start": 318,
                "page_end": 319,
                "text": "The free Hamming distance dfree for this code is 5.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert len(search_whole_book_text("dfree", [json.loads(chunks_path.read_text(encoding="utf-8"))])) == 1

    cols = ["id", "category", "question", "reference_answer", "evidence", "source_pages", "best_matching_snippet_if_any", "my_verdict", "my_note"]
    with spot_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerow({"id": "b1", "category": "book", "question": "Q1", "reference_answer": "A1", "evidence": "E1", "source_pages": "10", "best_matching_snippet_if_any": "", "my_verdict": "", "my_note": ""})
        w.writerow({"id": "u1", "category": "unanswerable", "question": "What is dfree?", "reference_answer": "REFUSE", "evidence": "[near_miss] dfree", "source_pages": "304", "best_matching_snippet_if_any": "", "my_verdict": "", "my_note": ""})

    cmds = iter(["f dfree", "s", "b found on p318", "u", "o", "q"])
    con = Console(file=StringIO(), force_terminal=False)
    counts = run_spot_check(
        csv_path=spot_path,
        chunks_path=chunks_path,
        input_fn=lambda _prompt="": next(cmds),
        console_obj=con,
    )
    assert counts["book"]["ok"] == 0
    assert counts["unanswerable"]["ok"] == 1

    # Resume finishes the skipped b1
    cmds2 = iter(["o"])
    counts2 = run_spot_check(
        csv_path=spot_path,
        chunks_path=chunks_path,
        input_fn=lambda _prompt="": next(cmds2),
        console_obj=con,
    )
    assert counts2["book"]["ok"] == 1
    assert counts2["unanswerable"]["ok"] == 1
