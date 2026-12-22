"""Mocked unit tests for P10 open-corpus CLI and G1 distilled grader & data builder (0 LLM calls)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from backend.app.config import Settings
from backend.app.graph.builder_v2 import run_agent_v2
from backend.app.graph.distilled_grader import score_passages_distilled
from backend.ingestion.parse import ParsedPage, ParseStats
from scripts.ingest_open import ingest_open_corpus
from training.build_data import build_training_pairs, export_audit_sample
from training.train_grader import train_classifier


def test_build_data_excludes_test_split_and_adjacent_gold_pages(tmp_path: Path):
    chunks = [
        {"chunk_id": "c1", "chapter": "Ch1", "page_start": 10, "page_end": 10, "text": "Gold passage on page 10."},
        {"chunk_id": "c2", "chapter": "Ch1", "page_start": 11, "page_end": 11, "text": "Adjacent p11 should be excluded."},
        {"chunk_id": "c3", "chapter": "Ch1", "page_start": 9, "page_end": 9, "text": "Adjacent p9 should be excluded."},
        {"chunk_id": "c4", "chapter": "Ch1", "page_start": 25, "page_end": 25, "text": "Hard negative same chapter p25."},
        {"chunk_id": "c5", "chapter": "Ch2", "page_start": 60, "page_end": 60, "text": "Easy negative other chapter p60."},
    ]
    dataset_rows = [
        {
            "id": "book_dev_1",
            "category": "book",
            "split": "dev",
            "question": "What is on page 10?",
            "chapter": "Ch1",
            "page_start": 10,
            "page_end": 10,
            "chunk_id": "c1",
        },
        {
            "id": "book_test_1",
            "category": "book",
            "split": "test",
            "question": "Held out test question",
            "chapter": "Ch1",
            "page_start": 25,
            "page_end": 25,
            "chunk_id": "c4",
        },
    ]

    pairs = build_training_pairs(dataset_rows, chunks, hard_negatives_per_pos=2, easy_negatives_per_pos=2)
    qids = {p["question_id"] for p in pairs}
    assert qids == {"book_dev_1"}

    neg_cids = {p["chunk_id"] for p in pairs if p["label"] == 0}
    assert "c2" not in neg_cids  # page 11 excluded (+/-1 of 10)
    assert "c3" not in neg_cids  # page 9 excluded (+/-1 of 10)
    assert "c4" in neg_cids      # hard negative kept
    assert "c5" in neg_cids      # easy negative kept

    audit_csv = tmp_path / "audit.csv"
    n_audit = export_audit_sample(pairs, audit_csv, sample_ratio=0.34)
    assert n_audit >= 1
    assert audit_csv.exists()

    jsonl_path = tmp_path / "pairs.jsonl"
    import json

    jsonl_path.write_text("\n".join(json.dumps(p) for p in pairs), encoding="utf-8")
    dry = train_classifier(data_path=jsonl_path, dry_run=True)
    assert dry["dry_run"] is True
    assert dry["total_pairs"] == len(pairs)


def test_distilled_grader_threshold_and_agentic_distilled_zero_llm_grader(tmp_path: Path):
    chunks = [
        {"chunk_id": "a", "text": "irrelevant"},
        {"chunk_id": "b", "text": "Shannon entropy definition [exact]"},
    ]
    scored = score_passages_distilled(
        "What is entropy?",
        chunks,
        threshold=0.60,
        scorer_fn=lambda _q, _texts: [0.15, 0.88],
    )
    assert scored["sufficient"] is True
    assert scored["useful_chunks"] == [2]
    assert len(scored["kept_chunks"]) == 1
    assert scored["kept_chunks"][0]["chunk_id"] == "b"

    cfg = Settings(
        LLM_STUB=True,
        KNOWLEDGE_BASE="open",
        CACHE_DIR=tmp_path / "cache",
        DATA_DIR=tmp_path / "data",
        PROCESSED_DIR=tmp_path / "processed",
    )
    with patch("backend.app.retrieval.embeddings._embed_query_cached", return_value=tuple([0.1] * 384)):
        res = run_agent_v2(
            "What is entropy?",
            grader_backend="distilled",
            distilled_scorer_fn=lambda _q, texts: [0.91] + [0.1] * (len(texts) - 1),
            settings=cfg,
            use_cache=False,
        )

    assert res["final_status"] == "answered_docs"
    grade_trace = [e for e in res["trace"] if e["node"] == "grade"][0]
    assert grade_trace["tokens"] == 0
    assert grade_trace["decision"].startswith("distilled:sufficient=True")


def test_ingest_open_corpus_dry_run_builds_local_bm25_without_pinecone(tmp_path: Path):
    in_dir = tmp_path / "docs"
    out_dir = tmp_path / "open"
    in_dir.mkdir(parents=True)
    fake_pages = [
        ParsedPage(
            doc_id="nist_fips_203",
            file_name="fips203.pdf",
            title="NIST FIPS 203",
            chapter="Section 1",
            page_number=1,
            page_label="1",
            text="Module-Lattice-Based Key-Encapsulation Mechanism Standard (ML-KEM) specifies key encapsulation.",
        )
    ]
    fake_stats = ParseStats(
        documents=1,
        total_pages=1,
        extractable_pages=1,
        kept_pages=1,
        skipped_empty_pages=0,
        empty_ratio=0.0,
    )
    with patch("scripts.ingest_open.parse_directory", return_value=(fake_pages, fake_stats)):
        summary = ingest_open_corpus(input_dir=in_dir, out_dir=out_dir, namespace="open-nist", apply=False)

    assert summary["applied_pinecone"] is False
    assert summary["upserted_vectors"] == 0
    assert (out_dir / "chunks.jsonl").exists()
    assert (out_dir / "bm25.pkl").exists()
