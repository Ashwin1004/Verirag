"""Interactive terminal spot-check CLI for `evals/spot_check.csv` (no LLM calls)."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Any, Callable

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evals.dataset import DEFAULT_DATASET_JSONL  # noqa: E402
from evals.review_cli import DEFAULT_CHUNKS_JSONL, load_chunks  # noqa: E402
from evals.triage import DEFAULT_SPOT_CHECK_CSV, search_whole_book_for_near_miss  # noqa: E402

DEFAULT_SPOT_CHECK_2_CSV = ROOT_DIR / "evals" / "spot_check_2.csv"
HUMAN_CHECK_REMINDER = (
    "Does the reference answer directly answer the question as asked, "
    "and does the evidence support every part of it?"
)
SPOT_CHECK_2_COLUMNS = [
    "id",
    "category",
    "question",
    "reference_answer",
    "evidence",
    "source_pages",
    "chunk_context_400",
    "my_verdict",
    "my_note",
]


def load_spot_check_csv(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Load `spot_check.csv` as `utf-8-sig`, returning `(fieldnames, rows)`."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Spot-check CSV not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(r) for r in reader]
    return fieldnames, rows


def save_spot_check_csv(
    csv_path: Path,
    fieldnames: list[str],
    rows: list[dict[str, str]],
) -> None:
    """Atomically write `spot_check.csv` as `utf-8-sig`."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in fieldnames})
    tmp_path.replace(csv_path)


def search_whole_book_text(
    query: str, chunks: list[dict[str, Any]], max_hits: int = 12
) -> list[dict[str, str]]:
    """Search every chunk in `chunks.jsonl` for `query` (case-insensitive) with 300-char context."""
    q = (query or "").strip()
    if not q:
        return []
    q_low = q.lower()
    hits: list[dict[str, str]] = []
    for chunk in chunks:
        txt = str(chunk.get("text") or "")
        pos = txt.lower().find(q_low)
        if pos == -1:
            continue
        p_start = int(chunk.get("page_start") or chunk.get("page_number") or 0)
        p_end = int(chunk.get("page_end") or p_start)
        pages = f"pp.{p_start}-{p_end}" if p_start != p_end else f"p.{p_start}"
        start = max(0, pos - 100)
        end = min(len(txt), pos + len(q) + 200)
        snippet = " ".join(txt[start:end].split())[:300]
        hits.append(
            {
                "chapter": str(chunk.get("chapter") or ""),
                "pages": pages,
                "snippet_300": snippet,
            }
        )
        if len(hits) >= max_hits:
            break
    return hits


def _spot_counts(rows: list[dict[str, str]]) -> dict[str, dict[str, int]]:
    """Return ok/bad/undecided counts per category in `spot_check.csv`."""
    stats: dict[str, dict[str, int]] = {
        cat: {"ok": 0, "bad": 0, "undecided": 0} for cat in ("unanswerable", "book")
    }
    for r in rows:
        cat = (r.get("category") or "").strip()
        if cat not in stats:
            stats[cat] = {"ok": 0, "bad": 0, "undecided": 0}
        v = (r.get("my_verdict") or "").strip().lower()
        if v == "ok":
            stats[cat]["ok"] += 1
        elif v == "bad":
            stats[cat]["bad"] += 1
        else:
            stats[cat]["undecided"] += 1
    return stats


def _render_spot_summary(con: Console, rows: list[dict[str, str]]) -> None:
    """Print progress summary table for `spot_check.csv`."""
    stats = _spot_counts(rows)
    tbl = Table(title="Spot-Check Progress")
    tbl.add_column("Category", style="bold")
    tbl.add_column("OK", justify="right")
    tbl.add_column("Bad", justify="right")
    tbl.add_column("Remaining", justify="right")
    for cat, s in stats.items():
        if s["ok"] + s["bad"] + s["undecided"] == 0:
            continue
        tbl.add_row(cat, str(s["ok"]), str(s["bad"]), str(s["undecided"]))
    con.print(tbl)


def _extract_chunk_context_400(chunk_text: str, evidence: str) -> str:
    """Return ~400 chars of chunk text centered around the evidence string."""
    txt = " ".join((chunk_text or "").split())
    ev = " ".join((evidence or "").split())
    if not txt:
        return ""
    pos = txt.find(ev) if ev else -1
    if pos == -1 and len(ev) >= 30:
        pos = txt.lower().find(ev[:40].lower())
    if pos == -1:
        return txt[:400]
    ev_len = max(len(ev), 40)
    if ev_len >= 400:
        return txt[max(0, pos - 100) : min(len(txt), pos + ev_len + 100)]
    pad = max(120, (400 - ev_len) // 2 + 120)
    start = max(0, pos - pad)
    end = min(len(txt), pos + ev_len + pad)
    return txt[start:end]


def build_spot_check_2_csv(
    *,
    dataset_jsonl_path: Path = DEFAULT_DATASET_JSONL,
    spot_check_path: Path = DEFAULT_SPOT_CHECK_CSV,
    chunks_path: Path = DEFAULT_CHUNKS_JSONL,
    out_path: Path = DEFAULT_SPOT_CHECK_2_CSV,
) -> int:
    """Build `spot_check_2.csv` for kept `book` rows not already in `spot_check.csv`."""
    import json

    if not dataset_jsonl_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_jsonl_path}")

    seen_ids: set[str] = set()
    if spot_check_path.exists():
        _, first_rows = load_spot_check_csv(spot_check_path)
        seen_ids = {r["id"] for r in first_rows}

    chunks = load_chunks(chunks_path)
    chunk_by_id = {c.get("chunk_id", ""): c for c in chunks}

    dataset_rows = [
        json.loads(line)
        for line in dataset_jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    remaining_book = [
        r for r in dataset_rows if r.get("category") == "book" and r.get("id") not in seen_ids
    ]

    out_rows: list[dict[str, str]] = []
    for r in remaining_book:
        cid = r.get("chunk_id", "")
        chunk = chunk_by_id.get(cid)
        if chunk is None:
            ev_norm = " ".join((r.get("evidence") or "").split())
            for cand in chunks:
                if ev_norm and ev_norm[:40].lower() in " ".join((cand.get("text") or "").split()).lower():
                    chunk = cand
                    break
        ctx = _extract_chunk_context_400(
            str(chunk.get("text") or "") if chunk else "",
            r.get("evidence", ""),
        )
        out_rows.append(
            {
                "id": r["id"],
                "category": "book",
                "question": r.get("question", ""),
                "reference_answer": r.get("reference_answer", ""),
                "evidence": r.get("evidence", ""),
                "source_pages": r.get("source_pages", ""),
                "chunk_context_400": ctx,
                "my_verdict": "",
                "my_note": "",
            }
        )

    save_spot_check_csv(out_path, SPOT_CHECK_2_COLUMNS, out_rows)
    return len(out_rows)


def _display_spot_row(
    con: Console,
    row: dict[str, str],
    chunks: list[dict[str, Any]],
    pos_num: int,
    remaining_num: int,
    *,
    show_reminder: bool = False,
) -> None:
    """Display one spot-check row with chunk context or whole-book hits."""
    cat = (row.get("category") or "").strip()
    rid = row.get("id", "")
    lines: list[str] = []
    if show_reminder:
        lines.append(f"[bold yellow]Reminder:[/bold yellow] {HUMAN_CHECK_REMINDER}")
    lines.extend(
        [
            f"[bold cyan]Question:[/bold cyan] {row.get('question', '')}",
            f"[bold green]Reference Answer:[/bold green] {row.get('reference_answer', '')}",
            f"[bold]Evidence / Note:[/bold] {row.get('evidence', '')}",
            f"[bold]Pages:[/bold] {row.get('source_pages', '') or '(n/a)'}",
        ]
    )
    if (row.get("chunk_context_400") or "").strip():
        lines.append(f"[bold magenta]Chunk Context (~400 chars):[/bold magenta] {row['chunk_context_400']}")
    if (row.get("best_matching_snippet_if_any") or "").strip():
        lines.append(f"[bold yellow]Best Snippet / Context:[/bold yellow] {row['best_matching_snippet_if_any']}")
    if (row.get("my_note") or "").strip():
        lines.append(f"[bold]Note:[/bold] {row['my_note']}")

    con.print(f"\n[bold]Spot-check {pos_num} of {remaining_num} remaining[/bold]")
    con.print(Panel("\n".join(lines), title=f"[{cat.upper()}] {rid}", border_style="cyan"))

    if cat == "unanswerable" and chunks:
        hits, num_flags = search_whole_book_for_near_miss(row.get("question", ""), chunks)
        if num_flags:
            con.print(Panel("\n".join(num_flags), title="NUMERIC VALUE DETECTED IN BOOK", border_style="bold red"))
        if hits:
            for idx, h in enumerate(hits[:5], start=1):
                con.print(
                    Panel(
                        Text(h["snippet_300"]),
                        title=f"Whole-Book Hit #{idx} | {h['chapter']} ({h['pages']}) | term='{h['term']}'",
                        border_style="yellow",
                    )
                )
        else:
            con.print("[dim]Whole-book search: 0 hits for question anchor/detail terms.[/dim]")


def run_spot_check(
    *,
    csv_path: Path = DEFAULT_SPOT_CHECK_CSV,
    chunks_path: Path = DEFAULT_CHUNKS_JSONL,
    input_fn: Callable[[str], str] = input,
    console_obj: Console | None = None,
    show_reminder: bool | None = None,
) -> dict[str, dict[str, int]]:
    """Run interactive terminal spot-check on `spot_check.csv` or `--file` target."""
    con = console_obj or Console()
    fieldnames, rows = load_spot_check_csv(csv_path)
    chunks = load_chunks(chunks_path)
    reminder_flag = (
        show_reminder
        if show_reminder is not None
        else ("chunk_context_400" in fieldnames or csv_path.name == "spot_check_2.csv")
    )

    undecided = [i for i, r in enumerate(rows) if not (r.get("my_verdict") or "").strip()]
    con.print(
        f"[bold green]Loaded {len(rows)} spot-check rows from {csv_path.name}[/bold green] "
        f"({len(rows) - len(undecided)} decided, {len(undecided)} remaining)."
    )
    con.print(
        "[dim]Keys: [bold]o[/bold]=ok, [bold]b[/bold]=bad (optional: 'b <note>'), "
        "[bold]s[/bold]=skip, [bold]u[/bold]=undo, [bold]f <text>[/bold]=Ctrl+F book search, "
        "[bold]?[/bold]=summary, [bold]q[/bold]=save & quit[/dim]"
    )

    skipped: list[int] = []
    history: list[tuple[int, dict[str, str]]] = []
    pos = 0

    while True:
        if pos >= len(undecided):
            if skipped:
                undecided = skipped
                skipped = []
                pos = 0
                con.print("[cyan]Re-visiting skipped rows...[/cyan]")
            else:
                con.print("[bold green]All spot-check rows decided![/bold green]")
                break

        row_idx = undecided[pos]
        row = rows[row_idx]
        if (row.get("my_verdict") or "").strip():
            pos += 1
            continue

        remaining = len(undecided) - pos + len(skipped)
        _display_spot_row(
            con,
            row,
            chunks,
            pos + 1,
            remaining,
            show_reminder=reminder_flag,
        )

        while True:
            try:
                raw = input_fn("Action [o/b/s/u/f <text>/?/q]: ").strip()
            except (EOFError, KeyboardInterrupt):
                save_spot_check_csv(csv_path, fieldnames, rows)
                _render_spot_summary(con, rows)
                con.print(f"[green]Saved to {csv_path}. Goodbye![/green]")
                return _spot_counts(rows)
            if not raw:
                continue
            cmd = raw[0].lower()
            rest = raw[1:].strip()

            if cmd == "?":
                _render_spot_summary(con, rows)
                continue

            if cmd == "q":
                save_spot_check_csv(csv_path, fieldnames, rows)
                _render_spot_summary(con, rows)
                con.print(f"[green]Saved to {csv_path}. Goodbye![/green]")
                return _spot_counts(rows)

            if cmd == "f":
                query = rest or input_fn("Search book text: ").strip()
                hits = search_whole_book_text(query, chunks)
                if not hits:
                    con.print(f"[yellow]No hits for '{query}' in chunks.jsonl.[/yellow]")
                else:
                    con.print(f"[cyan]Found {len(hits)} hit(s) for '{query}':[/cyan]")
                    for i, h in enumerate(hits, start=1):
                        con.print(
                            Panel(
                                Text(h["snippet_300"]),
                                title=f"Search #{i} | {h['chapter']} ({h['pages']})",
                                border_style="blue",
                            )
                        )
                continue

            if cmd == "u":
                if not history:
                    con.print("[yellow]Nothing to undo.[/yellow]")
                    continue
                prev_idx, snapshot = history.pop()
                rows[prev_idx] = snapshot
                save_spot_check_csv(csv_path, fieldnames, rows)
                con.print(f"[yellow]Undid verdict on {snapshot.get('id', '')}.[/yellow]")
                undecided.insert(pos, prev_idx)
                break

            if cmd == "s":
                skipped.append(row_idx)
                pos += 1
                break

            if cmd in ("o", "b"):
                snapshot = dict(row)
                history.append((row_idx, snapshot))
                row["my_verdict"] = "ok" if cmd == "o" else "bad"
                if rest:
                    row["my_note"] = rest
                save_spot_check_csv(csv_path, fieldnames, rows)
                pos += 1
                break

            con.print("[red]Unknown command. Use o, b, s, u, f <text>, ?, or q.[/red]")

    save_spot_check_csv(csv_path, fieldnames, rows)
    _render_spot_summary(con, rows)
    return _spot_counts(rows)


DEFAULT_SPOT_CHECK_REPORT = ROOT_DIR / "evals" / "spot_check_report.md"
CONFIRM_PHRASE = "I reviewed evals/spot_check_report.md"


def parse_report_proposed_verdicts(report_path: Path) -> dict[str, str]:
    """Parse `{id: 'ok'|'bad'}` from the `## Proposed Verdicts` table in `spot_check_report.md`."""
    if not report_path.exists():
        raise FileNotFoundError(
            f"Spot-check report not found: {report_path}. Run `python evals/spot_check_report.py` first."
        )
    verdicts: dict[str, str] = {}
    in_table = False
    for raw_line in report_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line == "## Proposed Verdicts":
            in_table = True
            continue
        if in_table and line.startswith("## "):
            break
        if in_table and line.startswith("|"):
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) >= 3 and parts[0] not in {"ID", "---"} and parts[2].lower() in {"ok", "bad"}:
                verdicts[parts[0]] = parts[2].lower()
    if not verdicts:
        raise ValueError(f"Could not parse any proposed verdicts from {report_path}.")
    return verdicts


def confirm_from_report(
    *,
    csv_path: Path = DEFAULT_SPOT_CHECK_CSV,
    report_path: Path = DEFAULT_SPOT_CHECK_REPORT,
    override_ids: list[str] | None = None,
    input_fn: Callable[[str], str] = input,
    console_obj: Console | None = None,
) -> dict[str, int]:
    """Prompt for exact confirmation phrase, then apply report verdicts to undecided rows."""
    con = console_obj or Console()
    typed = input_fn(f"Type exactly '{CONFIRM_PHRASE}' to apply report verdicts: ").strip()
    if typed != CONFIRM_PHRASE:
        raise ValueError(
            f"Confirmation phrase did not match '{CONFIRM_PHRASE}'. No changes written to {csv_path}."
        )

    proposed = parse_report_proposed_verdicts(report_path)
    fieldnames, rows = load_spot_check_csv(csv_path)
    overrides = {oid.strip() for oid in (override_ids or []) if oid.strip()}

    undecided_ids = {
        r["id"] for r in rows if not (r.get("my_verdict") or "").strip()
    }
    unknown_overrides = sorted(overrides - undecided_ids)
    if unknown_overrides:
        raise ValueError(
            f"Override ID(s) not found among undecided rows in {csv_path}: {', '.join(unknown_overrides)}"
        )

    confirmed_count = 0
    overridden_count = 0
    untouched_count = 0

    for row in rows:
        if (row.get("my_verdict") or "").strip():
            untouched_count += 1
            continue
        rid = row["id"]
        if rid not in proposed:
            raise ValueError(f"Row '{rid}' is undecided in {csv_path} but missing from {report_path}.")
        prop_v = proposed[rid]
        if rid in overrides:
            row["my_verdict"] = "bad" if prop_v == "ok" else "ok"
            row["my_note"] = "report-overridden"
            overridden_count += 1
        else:
            row["my_verdict"] = prop_v
            row["my_note"] = "report-confirmed"
            confirmed_count += 1

    save_spot_check_csv(csv_path, fieldnames, rows)
    con.print(
        f"[green]Confirmed {confirmed_count} row(s), overridden {overridden_count} row(s) "
        f"(untouched already-decided: {untouched_count}).[/green]"
    )
    _render_spot_summary(con, rows)
    return {
        "confirmed": confirmed_count,
        "overridden": overridden_count,
        "untouched": untouched_count,
    }


def main() -> int:
    """CLI entry point for `evals/spot_check_cli.py`."""
    parser = argparse.ArgumentParser(description="Interactive terminal spot-checker for evals/spot_check.csv")
    parser.add_argument("--csv", type=Path, default=DEFAULT_SPOT_CHECK_CSV)
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Optional CSV path to spot-check (for example evals/spot_check_2.csv).",
    )
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_JSONL)
    parser.add_argument("--report", type=Path, default=DEFAULT_SPOT_CHECK_REPORT)
    parser.add_argument(
        "--confirm-from-report",
        action="store_true",
        help="Confirm proposed verdicts from evals/spot_check_report.md after exact phrase check.",
    )
    parser.add_argument(
        "--override",
        type=str,
        default="",
        help="Comma-separated IDs to flip from their proposed verdict in --confirm-from-report.",
    )
    parser.add_argument(
        "--build-spot-check-2",
        action="store_true",
        help="Build evals/spot_check_2.csv from kept book rows not in spot_check.csv.",
    )
    args = parser.parse_args()

    target_csv = args.file if args.file is not None else args.csv

    if args.build_spot_check_2:
        n = build_spot_check_2_csv(
            spot_check_path=args.csv,
            chunks_path=args.chunks,
            out_path=args.file if args.file is not None else DEFAULT_SPOT_CHECK_2_CSV,
        )
        print(f"Built {target_csv if args.file else DEFAULT_SPOT_CHECK_2_CSV} with {n} row(s).")
        return 0

    if args.confirm_from_report:
        if args.file is not None or target_csv.name == "spot_check_2.csv":
            raise ValueError(
                "--confirm-from-report is disabled for human-only check files (spot_check_2.csv)."
            )
        ov_list = [x.strip() for x in args.override.split(",") if x.strip()]
        confirm_from_report(
            csv_path=target_csv,
            report_path=args.report,
            override_ids=ov_list,
        )
        return 0

    run_spot_check(
        csv_path=target_csv,
        chunks_path=args.chunks,
        show_reminder=(True if args.file is not None else None),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
