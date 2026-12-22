"""Compute human-vs-judge agreement rate from a completed `evals/judge_audit.csv`."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DEFAULT_AUDIT_CSV = ROOT_DIR / "evals" / "judge_audit.csv"
console = Console()


def _parse_verdict(raw: str, judge_correct: int) -> bool:
    """Return True if human `my_verdict` agrees with `judge_correct`."""
    val = raw.strip().lower()
    if val in {"agree", "yes", "y", "true", "match"}:
        return True
    if val in {"disagree", "no", "n", "false", "mismatch"}:
        return False
    if val in {"0", "1"}:
        return int(val) == judge_correct
    raise ValueError(
        f"Invalid my_verdict '{raw}'. Expected '0', '1', 'agree', or 'disagree'."
    )


def compute_judge_agreement(audit_csv_path: Path = DEFAULT_AUDIT_CSV) -> dict[str, Any]:
    """Read filled `judge_audit.csv` and compute agreement rate and disagreements."""
    if not audit_csv_path.exists():
        raise FileNotFoundError(f"Judge audit CSV not found: {audit_csv_path}")

    with audit_csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    if not rows:
        raise ValueError("Judge audit CSV has no rows.")

    missing = [r["id"] for r in rows if not (r.get("my_verdict") or "").strip()]
    if missing:
        preview = ", ".join(missing[:10])
        raise ValueError(
            f"Refusing to compute agreement: {len(missing)} row(s) have empty `my_verdict`: {preview}"
        )

    agreed = 0
    disagreements: list[dict[str, str]] = []
    for row in rows:
        j_corr = int(row["judge_correct"])
        is_match = _parse_verdict(row["my_verdict"], j_corr)
        if is_match:
            agreed += 1
        else:
            disagreements.append(
                {
                    "id": row["id"],
                    "category": row["category"],
                    "judge_correct": str(j_corr),
                    "my_verdict": row["my_verdict"].strip(),
                    "question": row["question"][:80],
                    "judge_correct_reason": row["judge_correct_reason"],
                }
            )

    total = len(rows)
    return {
        "total": total,
        "agreed": agreed,
        "disagreed": total - agreed,
        "agreement_rate": agreed / total,
        "disagreements": disagreements,
    }


def main() -> int:
    """CLI entry point to print judge audit agreement statistics."""
    parser = argparse.ArgumentParser(description="Compute human-vs-judge agreement rate")
    parser.add_argument("--csv", type=Path, default=DEFAULT_AUDIT_CSV)
    args = parser.parse_args()

    stats = compute_judge_agreement(args.csv)
    console.print(
        f"[bold]Judge Agreement:[/bold] {stats['agreed']}/{stats['total']} "
        f"({stats['agreement_rate'] * 100:.1f}%)"
    )
    if stats["disagreements"]:
        tbl = Table(title="Disagreements")
        tbl.add_column("ID")
        tbl.add_column("Cat")
        tbl.add_column("Judge")
        tbl.add_column("Human")
        tbl.add_column("Judge Reason")
        for d in stats["disagreements"]:
            tbl.add_row(
                d["id"],
                d["category"],
                d["judge_correct"],
                d["my_verdict"],
                d["judge_correct_reason"],
            )
        console.print(tbl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
