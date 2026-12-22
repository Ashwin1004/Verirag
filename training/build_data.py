"""Build leak-safe training pairs `(question, passage, label)` for distilled grader (Phase G1)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import ROOT_DIR as APP_ROOT

DEFAULT_DATASET = APP_ROOT / "evals" / "dataset.jsonl"
DEFAULT_CHUNKS = APP_ROOT / "data" / "processed" / "chunks.jsonl"
DEFAULT_OUT_DIR = APP_ROOT / "training" / "data"


def _pages_overlap_or_adjacent(
    chunk: dict[str, Any],
    gold_start: int,
    gold_end: int,
    margin: int = 1,
) -> bool:
    """Return True if `chunk` overlaps `[gold_start - margin, gold_end + margin]`."""
    if gold_start <= 0:
        return False
    c_start = int(chunk.get("page_start") or chunk.get("page_number") or 0)
    c_end = int(chunk.get("page_end") or c_start)
    if c_start <= 0:
        return False
    return c_end >= (gold_start - margin) and c_start <= (gold_end + margin)


def build_training_pairs(
    dataset_rows: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    *,
    hard_negatives_per_pos: int = 2,
    easy_negatives_per_pos: int = 2,
    max_calls_per_run: int = 0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Construct leak-free positive + hard/easy negative pairs from dev-split book questions.

    Never emits negatives within +/- 1 page of the question's gold page range.
    Test-split evaluation questions are excluded completely to prevent test contamination.
    """
    _ = max_calls_per_run  # reserved for optional teacher augmentation runs
    rng = random.Random(seed)
    chunk_by_id = {str(c.get("chunk_id") or ""): c for c in chunks}
    pairs: list[dict[str, Any]] = []

    for row in dataset_rows:
        if row.get("split") == "test":
            continue
        if row.get("category") != "book":
            continue

        q = str(row.get("question") or "").strip()
        qid = str(row.get("id") or "")
        gold_cid = str(row.get("chunk_id") or "")
        gold_ch = str(row.get("chapter") or "")
        g_start = int(row.get("page_start") or 0)
        g_end = int(row.get("page_end") or g_start)
        gold_chunk = chunk_by_id.get(gold_cid)
        if not gold_chunk or not q:
            continue

        pairs.append(
            {
                "question_id": qid,
                "question": q,
                "chunk_id": gold_cid,
                "passage": str(gold_chunk.get("text") or ""),
                "label": 1,
                "pair_type": "positive_gold",
                "split": row.get("split", "dev"),
            }
        )

        # Eligible negatives exclude +/-1 page around gold pages (and non-empty text)
        safe_negatives = [
            c
            for c in chunks
            if str(c.get("chunk_id") or "") != gold_cid
            and not _pages_overlap_or_adjacent(c, g_start, g_end, margin=1)
            and str(c.get("text") or "").strip()
        ]
        hard_pool = [c for c in safe_negatives if gold_ch and str(c.get("chapter") or "") == gold_ch]
        easy_pool = [c for c in safe_negatives if not gold_ch or str(c.get("chapter") or "") != gold_ch]

        rng.shuffle(hard_pool)
        rng.shuffle(easy_pool)

        chosen_hard = hard_pool[:hard_negatives_per_pos]
        chosen_easy = easy_pool[:easy_negatives_per_pos]

        for neg in chosen_hard:
            pairs.append(
                {
                    "question_id": qid,
                    "question": q,
                    "chunk_id": str(neg.get("chunk_id") or ""),
                    "passage": str(neg.get("text") or ""),
                    "label": 0,
                    "pair_type": "hard_negative_same_chapter",
                    "split": row.get("split", "dev"),
                }
            )
        for neg in chosen_easy:
            pairs.append(
                {
                    "question_id": qid,
                    "question": q,
                    "chunk_id": str(neg.get("chunk_id") or ""),
                    "passage": str(neg.get("text") or ""),
                    "label": 0,
                    "pair_type": "easy_negative_other_chapter",
                    "split": row.get("split", "dev"),
                }
            )

    return pairs


def export_audit_sample(
    pairs: list[dict[str, Any]],
    out_csv: Path,
    *,
    sample_ratio: float = 0.10,
    seed: int = 42,
) -> int:
    """Export a stratified/random `sample_ratio` subset for manual label-noise inspection."""
    rng = random.Random(seed)
    copy_pairs = list(pairs)
    rng.shuffle(copy_pairs)
    k = max(1, round(len(copy_pairs) * sample_ratio)) if copy_pairs else 0
    sample = copy_pairs[:k]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["question_id", "pair_type", "label", "question", "passage", "human_label_ok"],
        )
        writer.writeheader()
        for item in sample:
            writer.writerow(
                {
                    "question_id": item["question_id"],
                    "pair_type": item["pair_type"],
                    "label": item["label"],
                    "question": item["question"],
                    "passage": item["passage"][:400],
                    "human_label_ok": "",
                }
            )
    return len(sample)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leak-safe distilled grader training pairs")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-calls-per-run", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.dataset.exists() or not args.chunks.exists():
        raise FileNotFoundError("Both evals/dataset.jsonl and data/processed/chunks.jsonl are required.")

    dataset_rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    chunks = [json.loads(line) for line in args.chunks.read_text(encoding="utf-8").splitlines() if line.strip()]
    pairs = build_training_pairs(
        dataset_rows,
        chunks,
        max_calls_per_run=args.max_calls_per_run,
        seed=args.seed,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "grader_pairs.jsonl"
    out_jsonl.write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + ("\n" if pairs else ""),
        encoding="utf-8",
    )
    audit_n = export_audit_sample(pairs, args.out_dir / "label_noise_audit.csv", seed=args.seed)
    print(f"Wrote {len(pairs)} training pairs to {out_jsonl} (audit sample rows={audit_n}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
