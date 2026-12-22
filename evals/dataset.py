"""Dataset export, review CSV import validation, stratified dev/test split, and loading."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal

from rich.console import Console

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

REVIEW_COLUMNS = [
    "id",
    "category",
    "question",
    "reference_answer",
    "evidence",
    "source_pages",
    "source_url",
    "general_knowledge_risk",
    "review_status",
    "my_notes",
    "keep",
]

DEFAULT_REVIEW_CSV = ROOT_DIR / "evals" / "review.csv"
DEFAULT_META_JSON = ROOT_DIR / "evals" / "drafts_meta.json"
DEFAULT_DATASET_JSONL = ROOT_DIR / "evals" / "dataset.jsonl"

console = Console()


def parse_source_pages(source_pages: str) -> tuple[int, int]:
    """Parse `'44'` or `'44-45'` into `(page_start, page_end)`."""
    raw = (source_pages or "").strip()
    if not raw:
        return 0, 0
    if "-" in raw:
        left, right = raw.split("-", 1)
        return int(left.strip()), int(right.strip())
    num = int(raw)
    return num, num


def assign_stratified_splits(
    rows: list[dict[str, Any]],
    *,
    dev_ratio: float = 0.30,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Assign deterministic `'dev'` (30%) / `'test'` (70%) splits stratified by category."""
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cat[str(row.get("category") or "unknown")].append(row)

    dev_ids: set[str] = set()
    for cat in sorted(by_cat):
        cat_rows = list(by_cat[cat])
        cat_rows.sort(key=lambda r: str(r.get("id", "")))
        rng.shuffle(cat_rows)
        n_dev = round(len(cat_rows) * dev_ratio)
        if len(cat_rows) > 1:
            n_dev = max(1, min(len(cat_rows) - 1, n_dev))
        for r in cat_rows[:n_dev]:
            dev_ids.add(str(r["id"]))

    result: list[dict[str, Any]] = []
    for row in rows:
        updated = dict(row)
        updated["split"] = "dev" if str(row["id"]) in dev_ids else "test"
        result.append(updated)
    return result


def export_review_csv(
    drafts: list[dict[str, Any]],
    review_csv_path: Path = DEFAULT_REVIEW_CSV,
    meta_json_path: Path = DEFAULT_META_JSON,
) -> None:
    """Export evaluation drafts to `review.csv` and sidecar metadata to `drafts_meta.json`."""
    review_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with review_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for item in drafts:
            writer.writerow(
                {
                    "id": item.get("id", ""),
                    "category": item.get("category", ""),
                    "question": item.get("question", ""),
                    "reference_answer": item.get("reference_answer", ""),
                    "evidence": item.get("evidence", ""),
                    "source_pages": item.get("source_pages", ""),
                    "source_url": item.get("source_url", ""),
                    "general_knowledge_risk": item.get("general_knowledge_risk", ""),
                    "review_status": "",
                    "my_notes": "",
                    "keep": "",
                }
            )

    meta_map = {
        item["id"]: {
            "chapter": item.get("chapter", ""),
            "chunk_id": item.get("chunk_id", ""),
            "page_start": item.get("page_start", 0),
            "page_end": item.get("page_end", 0),
            "question_type": item.get("question_type", ""),
            "retrieval_date": item.get("retrieval_date", ""),
            "general_knowledge_risk": item.get("general_knowledge_risk", ""),
            "general_knowledge_reason": item.get("general_knowledge_reason", ""),
        }
        for item in drafts
    }
    meta_json_path.write_text(json.dumps(meta_map, indent=2, ensure_ascii=False), encoding="utf-8")


def import_review_csv(
    review_csv_path: Path = DEFAULT_REVIEW_CSV,
    dataset_jsonl_path: Path = DEFAULT_DATASET_JSONL,
    meta_json_path: Path = DEFAULT_META_JSON,
    *,
    dev_ratio: float = 0.30,
    seed: int = 42,
) -> dict[str, Any]:
    """Build `dataset.jsonl` from reviewed rows where `review_status == 'ok'` and `keep == 'yes'`.

    Assigns a fixed-seed stratified `dev` (30%) / `test` (70%) split and refuses to run if
    any row is unreviewed.
    """
    if not review_csv_path.exists():
        raise FileNotFoundError(f"Review CSV not found: {review_csv_path}")

    meta_map: dict[str, dict[str, Any]] = {}
    if meta_json_path.exists():
        meta_map = json.loads(meta_json_path.read_text(encoding="utf-8"))

    with review_csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    if not rows:
        raise ValueError("Review CSV contains no rows.")

    unreviewed_ids: list[str] = []
    accepted: list[dict[str, Any]] = []

    for idx, row in enumerate(rows, start=1):
        row_id = (row.get("id") or f"row_{idx}").strip()
        status = (row.get("review_status") or "").strip().lower()
        keep = (row.get("keep") or "").strip().lower()
        if not status or not keep:
            unreviewed_ids.append(row_id)
            continue
        if status == "ok" and keep == "yes":
            extra = meta_map.get(row_id, {})
            p_start, p_end = parse_source_pages(row.get("source_pages", ""))
            gk_risk = (
                (row.get("general_knowledge_risk") or extra.get("general_knowledge_risk") or "")
                .strip()
                .lower()
            )
            record = {
                "id": row_id,
                "category": (row.get("category") or "").strip(),
                "question": (row.get("question") or "").strip(),
                "reference_answer": (row.get("reference_answer") or "").strip(),
                "evidence": (row.get("evidence") or "").strip(),
                "source_pages": (row.get("source_pages") or "").strip(),
                "page_start": int(extra.get("page_start") or p_start),
                "page_end": int(extra.get("page_end") or p_end),
                "source_url": (row.get("source_url") or "").strip(),
                "general_knowledge_risk": gk_risk,
                "chapter": extra.get("chapter", ""),
                "chunk_id": extra.get("chunk_id", ""),
                "question_type": extra.get("question_type", ""),
                "retrieval_date": extra.get("retrieval_date", ""),
                "my_notes": (row.get("my_notes") or "").strip(),
            }
            accepted.append(record)

    if unreviewed_ids:
        preview = ", ".join(unreviewed_ids[:10])
        suffix = f" (+{len(unreviewed_ids) - 10} more)" if len(unreviewed_ids) > 10 else ""
        raise ValueError(
            f"Refusing to build {dataset_jsonl_path}: {len(unreviewed_ids)} row(s) are unreviewed "
            f"(missing review_status or keep): {preview}{suffix}"
        )

    split_records = assign_stratified_splits(accepted, dev_ratio=dev_ratio, seed=seed)

    dataset_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with dataset_jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in split_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    counts: dict[str, Any] = dict(Counter(rec["category"] for rec in split_records))
    counts["total"] = len(split_records)
    counts["dev"] = sum(1 for r in split_records if r["split"] == "dev")
    counts["test"] = sum(1 for r in split_records if r["split"] == "test")
    return counts


def load_eval_dataset(
    *,
    allow_unreviewed: bool = False,
    split: Literal["all", "dev", "test"] = "test",
    category: str | None = None,
    limit: int | None = None,
    dataset_jsonl_path: Path = DEFAULT_DATASET_JSONL,
    review_csv_path: Path = DEFAULT_REVIEW_CSV,
    meta_json_path: Path = DEFAULT_META_JSON,
) -> list[dict[str, Any]]:
    """Load evaluation rows filtered by `split` (`all|dev|test`), `category`, and `limit`."""
    rows: list[dict[str, Any]] = []
    if allow_unreviewed:
        if not review_csv_path.exists():
            raise FileNotFoundError(f"Draft review CSV not found: {review_csv_path}")
        meta_map = (
            json.loads(meta_json_path.read_text(encoding="utf-8"))
            if meta_json_path.exists()
            else {}
        )
        with review_csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                row_id = (row.get("id") or "").strip()
                extra = meta_map.get(row_id, {})
                p_start, p_end = parse_source_pages(row.get("source_pages", ""))
                rows.append(
                    {
                        "id": row_id,
                        "category": (row.get("category") or "").strip(),
                        "question": (row.get("question") or "").strip(),
                        "reference_answer": (row.get("reference_answer") or "").strip(),
                        "evidence": (row.get("evidence") or "").strip(),
                        "source_pages": (row.get("source_pages") or "").strip(),
                        "page_start": int(extra.get("page_start") or p_start),
                        "page_end": int(extra.get("page_end") or p_end),
                        "source_url": (row.get("source_url") or "").strip(),
                        "general_knowledge_risk": (row.get("general_knowledge_risk") or "").strip(),
                        "chapter": extra.get("chapter", ""),
                        "chunk_id": extra.get("chunk_id", ""),
                        "question_type": extra.get("question_type", ""),
                        "retrieval_date": extra.get("retrieval_date", ""),
                    }
                )
        rows = assign_stratified_splits(rows)
    else:
        if not dataset_jsonl_path.exists():
            raise FileNotFoundError(
                f"Reviewed dataset not found at {dataset_jsonl_path}. "
                "Complete review in evals/review.csv and run `python -m evals.dataset --import` first."
            )
        for line in dataset_jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))

    if split != "all":
        rows = [r for r in rows if r.get("split") == split]
    if category:
        rows = [r for r in rows if r.get("category") == category]
    if limit is not None and limit > 0:
        rows = rows[:limit]
    return rows


def main() -> int:
    """CLI entry point for importing `evals/review.csv` into `evals/dataset.jsonl`."""
    parser = argparse.ArgumentParser(description="VeriRAG evaluation dataset utilities")
    parser.add_argument("--import", dest="do_import", action="store_true", help="Import reviewed CSV")
    parser.add_argument("--csv", type=Path, default=DEFAULT_REVIEW_CSV)
    parser.add_argument("--out", type=Path, default=DEFAULT_DATASET_JSONL)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META_JSON)
    parser.add_argument("--dev-ratio", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.do_import:
        counts = import_review_csv(
            args.csv,
            args.out,
            args.meta,
            dev_ratio=args.dev_ratio,
            seed=args.seed,
        )
        console.print(f"[green]Imported {args.out}:[/green] {counts}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
