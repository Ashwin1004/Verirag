"""Sample 20 stratified evaluation results for manual judge calibration audit."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from rich.console import Console

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

AUDIT_COLUMNS = [
    "id",
    "category",
    "split",
    "question",
    "reference_answer",
    "system_answer",
    "judge_correct",
    "judge_correct_reason",
    "judge_faithful",
    "judge_faithful_reason",
    "judge_refused",
    "judge_refusal_reason",
    "my_verdict",
]

DEFAULT_AUDIT_CSV = ROOT_DIR / "evals" / "judge_audit.csv"
RESULTS_DIR = ROOT_DIR / "evals" / "results"

console = Console()


def find_latest_result_json(variant: str = "baseline", results_dir: Path = RESULTS_DIR) -> Path:
    """Find the most recent non-smoke evaluation JSON file for `variant`."""
    candidates: list[tuple[float, Path]] = []
    for path in sorted(results_dir.glob(f"{variant}_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not payload.get("smoke_test") and payload.get("results"):
            candidates.append((path.stat().st_mtime, path))
    if not candidates:
        raise FileNotFoundError(f"No completed full result JSON found for '{variant}' in {results_dir}")
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return candidates[0][1]


def create_judge_audit(
    results_json_path: Path,
    out_csv_path: Path = DEFAULT_AUDIT_CSV,
    *,
    sample_size: int = 20,
    seed: int = 42,
) -> int:
    """Write a stratified random sample of `sample_size` judge decisions to `judge_audit.csv`."""
    payload = json.loads(results_json_path.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = list(payload.get("results", []))
    if not results:
        raise ValueError(f"No results found in {results_json_path}")

    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        by_cat[str(row.get("category") or "unknown")].append(row)

    total = len(results)
    selected: list[dict[str, Any]] = []
    # Allocate stratified counts proportionally across categories.
    allocs: dict[str, int] = {}
    for cat in sorted(by_cat):
        allocs[cat] = max(1, round(sample_size * (len(by_cat[cat]) / total)))
    # Adjust to hit exact sample_size if total >= sample_size.
    target = min(sample_size, total)
    while sum(allocs.values()) > target:
        largest = max(allocs, key=lambda c: allocs[c])
        if allocs[largest] > 1:
            allocs[largest] -= 1
        else:
            break
    while sum(allocs.values()) < target:
        largest = max(by_cat, key=lambda c: len(by_cat[c]) - allocs.get(c, 0))
        allocs[largest] += 1

    for cat in sorted(by_cat):
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        selected.extend(pool[: allocs[cat]])

    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with out_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=AUDIT_COLUMNS)
        writer.writeheader()
        for row in selected:
            writer.writerow(
                {
                    "id": row.get("id", ""),
                    "category": row.get("category", ""),
                    "split": row.get("split", ""),
                    "question": row.get("question", ""),
                    "reference_answer": row.get("reference_answer", ""),
                    "system_answer": row.get("answer", ""),
                    "judge_correct": row.get("correct", ""),
                    "judge_correct_reason": row.get("correct_reason", ""),
                    "judge_faithful": row.get("faithful", ""),
                    "judge_faithful_reason": row.get("faithful_reason", ""),
                    "judge_refused": row.get("refused", ""),
                    "judge_refusal_reason": row.get("refusal_reason", ""),
                    "my_verdict": "",
                }
            )

    return len(selected)


def main() -> int:
    """CLI entry point to generate `evals/judge_audit.csv`."""
    parser = argparse.ArgumentParser(description="Generate stratified 20-row judge audit CSV")
    parser.add_argument("--results", type=Path, default=None, help="Path to results JSON")
    parser.add_argument("--variant", type=str, default="baseline")
    parser.add_argument("--out", type=Path, default=DEFAULT_AUDIT_CSV)
    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res_path = args.results or find_latest_result_json(args.variant)
    count = create_judge_audit(res_path, args.out, sample_size=args.sample_size, seed=args.seed)
    console.print(f"[green]Wrote {count} stratified audit rows[/green] from {res_path} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
