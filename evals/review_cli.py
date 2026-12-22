"""Interactive terminal review CLI for `evals/review.csv` (no LLM calls)."""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DEFAULT_REVIEW_CSV = ROOT_DIR / "evals" / "review.csv"
DEFAULT_META_JSON = ROOT_DIR / "evals" / "drafts_meta.json"
DEFAULT_CHUNKS_JSONL = ROOT_DIR / "data" / "processed" / "chunks.jsonl"
DEFAULT_BACKUP_DIR = ROOT_DIR / "evals" / "review_backup"
DEFAULT_SPOT_CHECK_CSV = ROOT_DIR / "evals" / "spot_check.csv"
DEFAULT_SPOT_CHECK_2_CSV = ROOT_DIR / "evals" / "spot_check_2.csv"
DEFAULT_REVIEW_META_JSON = ROOT_DIR / "evals" / "review_meta.json"
DEFAULT_DATASET_JSONL = ROOT_DIR / "evals" / "dataset.jsonl"

TARGETS = {
    "book": 45,
    "web": 10,
    "unanswerable": 10,
    "near_miss": 3,
}

AUTHORITATIVE_DOMAINS = (
    "nist.gov",
    "ietf.org",
    "rfc-editor.org",
    "iso.org",
    "ieee.org",
    "etsi.org",
    "3gpp.org",
)

_TRACKING_PARAM_EXACT = {
    "ref",
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "igshid",
    "si",
    "_hsenc",
    "_hsmi",
}

_STOP_PROPER = {
    "What",
    "Which",
    "Why",
    "How",
    "When",
    "Where",
    "Who",
    "In",
    "The",
    "For",
    "According",
    "Does",
    "Is",
    "Are",
    "Book",
    "Chapter",
    "Section",
    "Example",
    "Figure",
    "Table",
}


def clean_url(url: str) -> str:
    """Strip common tracking query parameters (such as `?ref=...` and `utm_*`) from `url`."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    if not parsed.scheme or not parsed.netloc:
        return raw
    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAM_EXACT
    ]
    new_query = urlencode(kept_params)
    return urlunparse(parsed._replace(query=new_query))


def get_web_warnings(url: str) -> list[str]:
    """Return warning messages if `url` is non-authoritative or points to a draft/ipd doc."""
    warnings: list[str] = []
    raw = (url or "").strip()
    if not raw:
        return ["Missing source_url."]
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    if not any(host == dom or host.endswith("." + dom) for dom in AUTHORITATIVE_DOMAINS):
        warnings.append(f"Non-authoritative domain: '{host or raw}'")
    lower_full = raw.lower()
    if "draft" in lower_full:
        warnings.append("URL appears to be a draft document ('draft' in URL).")
    if re.search(r"(?:^|[./_-])ipd(?:[./_-]|$)", lower_full):
        warnings.append("URL appears to be an Initial Public Draft ('ipd' in URL).")
    return warnings


def extract_key_terms(question: str) -> list[str]:
    """Extract figure/table refs, technical symbols, and capitalized terms for book search."""
    terms: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        t = " ".join(term.strip().split())
        if len(t) < 2:
            return
        low = t.lower()
        if low not in seen:
            seen.add(low)
            terms.append(t)

    # Figure / Table / Equation references (and short Fig. alias)
    for m in re.finditer(r"\b(?:Figure|Fig\.|Table|Eq\.?)\s*\d+(?:\.\d+)*\b", question, re.IGNORECASE):
        ref = m.group(0)
        _add(ref)
        if ref.lower().startswith("figure "):
            _add("Fig. " + ref.split(None, 1)[1])

    # Mathematical notations and hyphenated / code terms like H(X), GF(3), Zeta-17, V.92
    for m in re.finditer(r"\b[A-Za-z]{1,4}\([^)]+\)|\b[A-Za-z]+-\d+\b|\b[A-Z]\.\d+\b", question):
        _add(m.group(0))

    # Hyphenated capitalized terms and multi-char acronyms / proper names
    for m in re.finditer(r"\b[A-Z][A-Za-z0-9]*(?:-[A-Z][A-Za-z0-9]*)+\b", question):
        _add(m.group(0))

    for m in re.finditer(r"\b[A-Z][A-Za-z0-9_]{2,}\b", question):
        tok = m.group(0)
        if tok not in _STOP_PROPER:
            _add(tok)

    # Fallback technical lowercase keywords if few terms found
    for kw in re.findall(r"\b[a-z]{5,}\b", question.lower()):
        if kw not in {"which", "where", "about", "there", "these", "those", "their", "would", "could", "should", "specific", "value", "numerical", "between", "chapter", "example", "described", "mentioned", "calculated", "using", "based"}:
            if len(terms) < 6:
                _add(kw)

    return terms[:8]


def _extract_snippet(text: str, term: str, width: int = 150) -> str:
    """Return a clean `width`-char snippet centered around `term` in `text`."""
    flat = " ".join(text.split())
    idx = flat.lower().find(term.lower())
    if idx == -1:
        return flat[:width]
    half = max(0, (width - len(term)) // 2)
    start = max(0, idx - half)
    end = min(len(flat), start + width)
    if end - start < width:
        start = max(0, end - width)
    return flat[start:end]


def search_chunks_for_terms(
    question: str,
    chunks: list[dict[str, Any]],
    max_matches: int = 3,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Search `chunks` for key terms in `question` and return `(term_counts, top_matches)`."""
    terms = extract_key_terms(question)
    term_counts: dict[str, int] = {t: 0 for t in terms}
    scored: list[tuple[int, int, dict[str, Any], str]] = []

    for chunk in chunks:
        txt = str(chunk.get("text") or "")
        low = txt.lower()
        matched = [t for t in terms if t.lower() in low]
        if matched:
            for t in matched:
                term_counts[t] += 1
            scored.append((len(matched), sum(low.count(t.lower()) for t in matched), chunk, matched[0]))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    top_matches: list[dict[str, Any]] = []
    for match_cnt, _freq, chunk, first_term in scored[:max_matches]:
        p_start = int(chunk.get("page_start") or chunk.get("page_number") or 0)
        p_end = int(chunk.get("page_end") or p_start)
        pages = f"p.{p_start}" if p_start == p_end else f"pp.{p_start}-{p_end}"
        top_matches.append(
            {
                "chapter": chunk.get("chapter", ""),
                "pages": pages,
                "matched_terms": match_cnt,
                "snippet": _extract_snippet(str(chunk.get("text") or ""), first_term, width=150),
            }
        )
    return term_counts, top_matches


def load_chunks(chunks_path: Path) -> list[dict[str, Any]]:
    """Load `chunks.jsonl` if present; return empty list otherwise."""
    if not chunks_path.exists():
        return []
    return [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_review_csv(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Load `review.csv` as `utf-8-sig`, returning `(fieldnames, rows)`."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Review CSV not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(r) for r in reader]
    return fieldnames, rows


def save_review_csv(
    csv_path: Path,
    fieldnames: list[str],
    rows: list[dict[str, str]],
    backup_path: Path | None = None,
) -> None:
    """Atomically write `rows` as `utf-8-sig` and update timestamped backup if provided."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in fieldnames})
    tmp_path.replace(csv_path)

    if backup_path is not None:
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        b_tmp = backup_path.with_suffix(".csv.tmp")
        with b_tmp.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({col: row.get(col, "") for col in fieldnames})
        b_tmp.replace(backup_path)


def is_decided(row: dict[str, str]) -> bool:
    """Return True if `row` already has non-empty `review_status` and `keep`."""
    return bool((row.get("review_status") or "").strip() and (row.get("keep") or "").strip())


def order_review_indices(rows: list[dict[str, str]]) -> list[int]:
    """Return undecided row indices ordered: web, unanswerable, book(GK=no), book(GK=yes)."""

    def _priority(idx: int) -> tuple[int, int]:
        row = rows[idx]
        cat = (row.get("category") or "").strip()
        if cat == "web":
            return (0, idx)
        if cat == "unanswerable":
            return (1, idx)
        if cat == "book":
            gk = (row.get("general_knowledge_risk") or "").strip().lower()
            return (3 if gk == "yes" else 2, idx)
        return (4, idx)

    undecided = [i for i in range(len(rows)) if not is_decided(rows[i])]
    undecided.sort(key=_priority)
    return undecided


def compute_counts(rows: list[dict[str, str]]) -> dict[str, dict[str, int]]:
    """Compute accepted, rejected, and undecided counts per category plus `near_miss`."""
    counts: dict[str, dict[str, int]] = {
        cat: {"accepted": 0, "rejected": 0, "undecided": 0}
        for cat in ("web", "unanswerable", "book")
    }
    counts["near_miss"] = {"accepted": 0, "rejected": 0, "undecided": 0}

    for row in rows:
        cat = (row.get("category") or "").strip()
        if cat not in counts:
            counts[cat] = {"accepted": 0, "rejected": 0, "undecided": 0}
        status = (row.get("review_status") or "").strip().lower()
        keep = (row.get("keep") or "").strip().lower()
        is_nm = cat == "unanswerable" and "[near_miss]" in (row.get("evidence") or "")

        if not status or not keep:
            bucket = "undecided"
        elif status == "ok" and keep == "yes":
            bucket = "accepted"
        else:
            bucket = "rejected"

        counts[cat][bucket] += 1
        if is_nm:
            counts["near_miss"][bucket] += 1

    return counts


def render_summary_table(console_obj: Console, rows: list[dict[str, str]]) -> None:
    """Print accepted, rejected, and undecided counts per category against targets."""
    counts = compute_counts(rows)
    table = Table(title="Review Progress & Counts")
    table.add_column("Category", style="bold")
    table.add_column("Accepted", justify="right")
    table.add_column("Rejected", justify="right")
    table.add_column("Undecided", justify="right")
    table.add_column("Target")

    for cat in ("web", "unanswerable", "book"):
        c = counts[cat]
        tgt = TARGETS[cat]
        badge = f" [green](TARGET REACHED {c['accepted']}/{tgt})[/green]" if c["accepted"] >= tgt else f"{c['accepted']}/{tgt}"
        table.add_row(cat, str(c["accepted"]), str(c["rejected"]), str(c["undecided"]), badge)

    nm = counts["near_miss"]
    table.add_row(
        "  └─ near_miss",
        str(nm["accepted"]),
        str(nm["rejected"]),
        str(nm["undecided"]),
        f"~{TARGETS['near_miss']}",
    )
    console_obj.print(table)


def _display_row(
    console_obj: Console,
    row: dict[str, str],
    rows: list[dict[str, str]],
    meta_map: dict[str, dict[str, Any]],
    chunks: list[dict[str, Any]],
    position_num: int,
    remaining_num: int,
) -> None:
    """Render one review row cleanly with rich panels and category-specific context."""
    counts = compute_counts(rows)
    prog_parts = []
    for cat in ("web", "unanswerable", "book"):
        acc = counts[cat]["accepted"]
        tgt = TARGETS[cat]
        mark = "[green]✓[/green]" if acc >= tgt else ""
        prog_parts.append(f"{cat}: {acc}/{tgt}{mark}")
    prog_parts.append(f"near_miss: {counts['near_miss']['accepted']}/~{TARGETS['near_miss']}")

    console_obj.print(
        f"\n[bold]Row {position_num} of {remaining_num} remaining[/bold]  |  " + "  |  ".join(prog_parts)
    )

    cat = (row.get("category") or "").strip()
    rid = row.get("id", "")
    header = f"[{cat.upper()}] {rid}"

    body_lines = [
        f"[bold cyan]Question:[/bold cyan] {row.get('question', '')}",
        f"[bold green]Reference Answer:[/bold green] {row.get('reference_answer', '')}",
    ]

    if cat == "book":
        extra = meta_map.get(rid, {})
        chapter = extra.get("chapter") or "(unknown chapter)"
        gk = (row.get("general_knowledge_risk") or "").strip()
        gk_tag = "[bold red]YES (general knowledge risk)[/bold red]" if gk == "yes" else "[green]no[/green]"
        body_lines.extend(
            [
                f"[bold]Chapter:[/bold] {chapter}  |  [bold]Pages:[/bold] {row.get('source_pages', '')}  |  [bold]GK Risk:[/bold] {gk_tag}",
                f"[bold]Evidence:[/bold] {row.get('evidence', '')}",
            ]
        )
    elif cat == "web":
        cleaned = clean_url(row.get("source_url", ""))
        row["source_url"] = cleaned
        body_lines.extend(
            [
                f"[bold]Source URL:[/bold] {cleaned}",
                f"[bold]Supporting Snippet:[/bold] {row.get('evidence', '')}",
            ]
        )
    elif cat == "unanswerable":
        body_lines.append(f"[bold]Note / Reason:[/bold] {row.get('evidence', '')}")

    if (row.get("my_notes") or "").strip():
        body_lines.append(f"[bold yellow]My Notes:[/bold yellow] {row['my_notes']}")

    console_obj.print(Panel("\n".join(body_lines), title=header, border_style="cyan"))

    if cat == "web":
        warnings = get_web_warnings(row.get("source_url", ""))
        if warnings:
            console_obj.print(
                Panel("\n".join(f"• {w}" for w in warnings), title="WEB URL WARNINGS", border_style="red")
            )

    if cat == "unanswerable":
        ev_and_notes = f"{row.get('evidence', '')} {row.get('my_notes', '')}"
        if "VERIFY_PROBE_FOUND_IN_BOOK" in ev_and_notes:
            console_obj.print(
                Panel(
                    "VERIFY_PROBE_FOUND_IN_BOOK: Automated check found the probe term in the textbook! Inspect matches below before accepting.",
                    title="LOUD WARNING",
                    border_style="bold red",
                )
            )
        if chunks:
            term_counts, matches = search_chunks_for_terms(row.get("question", ""), chunks)
            counts_line = ", ".join(f"'{t}': {cnt}" for t, cnt in term_counts.items()) or "(no terms extracted)"
            console_obj.print(f"[bold]Book term hits (chunks.jsonl):[/bold] {counts_line}")
            for idx, m in enumerate(matches, start=1):
                console_obj.print(
                    Panel(
                        Text(m["snippet"]),
                        title=f"Match #{idx} | {m['chapter']} ({m['pages']}) | {m['matched_terms']} term(s)",
                        border_style="yellow",
                    )
                )


def run_review(
    *,
    csv_path: Path = DEFAULT_REVIEW_CSV,
    meta_path: Path = DEFAULT_META_JSON,
    chunks_path: Path = DEFAULT_CHUNKS_JSONL,
    backup_dir: Path = DEFAULT_BACKUP_DIR,
    input_fn: Callable[[str], str] = input,
    console_obj: Console | None = None,
) -> dict[str, dict[str, int]]:
    """Run the interactive review session on `csv_path` with autosave and undo."""
    con = console_obj or Console()
    fieldnames, rows = load_review_csv(csv_path)

    # Normalize web URLs (strip tracking params) upfront so saved CSV stays clean.
    url_cleaned = False
    for r in rows:
        if (r.get("category") or "").strip() == "web":
            cleaned = clean_url(r.get("source_url", ""))
            if cleaned != (r.get("source_url") or ""):
                r["source_url"] = cleaned
                url_cleaned = True

    meta_map = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_path.exists()
        else {}
    )
    chunks = load_chunks(chunks_path)

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"review_{ts}.csv"
    if url_cleaned:
        save_review_csv(csv_path, fieldnames, rows, backup_path=backup_path)

    total_rows = len(rows)
    already_decided = sum(1 for r in rows if is_decided(r))
    con.print(
        f"[bold green]Loaded {total_rows} rows[/bold green] ({already_decided} already decided, "
        f"{total_rows - already_decided} remaining). Backup -> {backup_path}"
    )
    con.print(
        "[dim]Keys: [bold]o[/bold]=accept, [bold]n[/bold]=reject, [bold]e[/bold]=edit, "
        "[bold]s[/bold]=skip, [bold]u[/bold]=undo, [bold]?[/bold]=summary, [bold]q[/bold]=quit "
        "(you can type 'o <note>' or 'n <note>' or 'm <note>' before deciding)[/dim]"
    )

    queue = order_review_indices(rows)
    skipped: list[int] = []
    history: list[tuple[int, dict[str, str]]] = []
    pos = 0

    while True:
        if pos >= len(queue):
            if skipped:
                queue = skipped
                skipped = []
                pos = 0
                con.print("[cyan]Re-visiting skipped rows...[/cyan]")
            else:
                con.print("[bold green]All rows have been decided![/bold green]")
                break

        row_idx = queue[pos]
        row = rows[row_idx]
        if is_decided(row):
            pos += 1
            continue

        remaining = len(queue) - pos + len(skipped)
        _display_row(con, row, rows, meta_map, chunks, pos + 1, remaining)

        while True:
            raw_cmd = input_fn("Action [o/n/e/s/u/?/q] (or 'o <note>' / 'n <note>'): ").strip()
            if not raw_cmd:
                continue
            cmd = raw_cmd[0].lower()
            rest = raw_cmd[1:].strip()

            if cmd == "?":
                render_summary_table(con, rows)
                continue

            if cmd == "q":
                save_review_csv(csv_path, fieldnames, rows, backup_path=backup_path)
                render_summary_table(con, rows)
                con.print(f"[green]Saved to {csv_path}. Goodbye![/green]")
                return compute_counts(rows)

            if cmd == "u":
                if not history:
                    con.print("[yellow]Nothing to undo.[/yellow]")
                    continue
                prev_idx, snapshot = history.pop()
                rows[prev_idx] = snapshot
                save_review_csv(csv_path, fieldnames, rows, backup_path=backup_path)
                con.print(f"[yellow]Undid last decision on {snapshot.get('id', '')}.[/yellow]")
                queue.insert(pos, prev_idx)
                break

            if cmd == "s":
                skipped.append(row_idx)
                pos += 1
                break

            if cmd == "m":
                note = rest or input_fn("Note: ").strip()
                row["my_notes"] = note
                con.print("[dim]Note staged; now enter o (accept) or n (reject).[/dim]")
                continue

            if cmd == "e":
                snapshot = dict(row)
                new_q = input_fn(f"New question (Enter to keep): ").strip()
                if new_q:
                    row["question"] = new_q
                new_a = input_fn(f"New reference_answer (Enter to keep): ").strip()
                if new_a:
                    row["reference_answer"] = new_a
                while True:
                    decision = input_fn("Decision after edit [o=accept / n=reject / c=cancel]: ").strip()
                    if not decision:
                        continue
                    d_cmd = decision[0].lower()
                    d_rest = decision[1:].strip()
                    if d_cmd in ("o", "n"):
                        history.append((row_idx, snapshot))
                        row["review_status"] = "ok"
                        row["keep"] = "yes" if d_cmd == "o" else "no"
                        if d_rest:
                            row["my_notes"] = d_rest
                        save_review_csv(csv_path, fieldnames, rows, backup_path=backup_path)
                        pos += 1
                        break
                    if d_cmd == "c":
                        rows[row_idx] = snapshot
                        break
                break

            if cmd in ("o", "n"):
                snapshot = dict(row)
                history.append((row_idx, snapshot))
                row["review_status"] = "ok"
                row["keep"] = "yes" if cmd == "o" else "no"
                if rest:
                    row["my_notes"] = rest
                save_review_csv(csv_path, fieldnames, rows, backup_path=backup_path)

                cat = (row.get("category") or "").strip()
                if cmd == "o":
                    c_now = compute_counts(rows).get(cat, {}).get("accepted", 0)
                    tgt = TARGETS.get(cat, 0)
                    if tgt and c_now == tgt:
                        con.print(f"[bold green]Target reached for '{cat}' ({c_now}/{tgt})! You may continue or press q.[/bold green]")
                pos += 1
                break

            con.print("[red]Unknown command. Use o, n, e, s, u, m, ?, or q.[/red]")

    save_review_csv(csv_path, fieldnames, rows, backup_path=backup_path)
    render_summary_table(con, rows)
    return compute_counts(rows)


def apply_proposals(
    *,
    csv_path: Path = DEFAULT_REVIEW_CSV,
    spot_check_path: Path = DEFAULT_SPOT_CHECK_CSV,
    review_meta_path: Path = DEFAULT_REVIEW_META_JSON,
    backup_dir: Path = DEFAULT_BACKUP_DIR,
    console_obj: Console | None = None,
) -> dict[str, Any]:
    """Apply `proposed_decision` to undecided rows after validating `spot_check.csv`."""
    con = console_obj or Console()
    if not spot_check_path.exists():
        raise FileNotFoundError(
            f"Refusing to apply proposals: {spot_check_path} does not exist. Run `python evals/triage.py` first."
        )

    with spot_check_path.open("r", encoding="utf-8-sig", newline="") as fh:
        spot_rows = list(csv.DictReader(fh))
    if not spot_rows:
        raise ValueError(f"Refusing to apply proposals: {spot_check_path} has no rows.")

    missing = [r["id"] for r in spot_rows if not (r.get("my_verdict") or "").strip()]
    if missing:
        raise ValueError(
            f"Refusing to apply proposals: {len(missing)} row(s) in spot_check.csv lack `my_verdict`: {', '.join(missing[:10])}"
        )

    invalid = [
        (r["id"], r.get("my_verdict"))
        for r in spot_rows
        if (r.get("my_verdict") or "").strip().lower() not in {"ok", "bad"}
    ]
    if invalid:
        raise ValueError(
            f"Invalid my_verdict values (expected 'ok' or 'bad'): {invalid[:5]}"
        )

    book_spot = [r for r in spot_rows if (r.get("category") or "").strip() == "book"]
    unans_spot = [r for r in spot_rows if (r.get("category") or "").strip() == "unanswerable"]
    book_ok = sum(1 for r in book_spot if r["my_verdict"].strip().lower() == "ok")
    unans_ok = sum(1 for r in unans_spot if r["my_verdict"].strip().lower() == "ok")

    book_rate = (book_ok / len(book_spot)) if book_spot else 1.0
    unans_rate = (unans_ok / len(unans_spot)) if unans_spot else 1.0
    bad_rows = [r for r in spot_rows if r["my_verdict"].strip().lower() == "bad"]

    fieldnames, rows = load_review_csv(csv_path)
    if "proposed_decision" not in fieldnames:
        raise ValueError("review.csv does not have `proposed_decision` column. Run `python evals/triage.py` first.")

    # Gather next-best replacement candidates (excess valid rows rejected due to quota/not needed).
    replacements: dict[str, list[dict[str, str]]] = {"book": [], "unanswerable": []}
    for r in rows:
        if not is_decided(r) and (r.get("proposed_decision") or "").strip().lower() == "reject":
            reason = (r.get("proposed_reason") or "").lower()
            cat = (r.get("category") or "").strip()
            if cat in replacements and ("quota filled" in reason or "not needed" in reason):
                replacements[cat].append(r)

    min_book_ok = (14 if len(book_spot) == 15 else ((len(book_spot) * 14 + 14) // 15)) if book_spot else 0
    if book_ok < min_book_ok or unans_rate < 1.0:
        bad_by_cat = Counter((r.get("category") or "").strip() for r in bad_rows)
        con.print("[bold red]Spot-check gate failed! Proposals NOT applied.[/bold red]")
        con.print(
            f"Book ok: {book_ok}/{len(book_spot)} ({book_rate:.1%}, need >= {min_book_ok}/{len(book_spot)}) | "
            f"Unanswerable ok: {unans_ok}/{len(unans_spot)} ({unans_rate:.1%}, need 100%)"
        )
        for cat, cnt in bad_by_cat.items():
            cands = replacements.get(cat, [])[: max(3, cnt * 2)]
            con.print(f"[yellow]{cat} needs {cnt} replacement(s). Next-best candidates:[/yellow]")
            for c in cands:
                con.print(f"  - {c['id']}: {c['question'][:90]} ({c.get('proposed_reason', '')})")
        raise ValueError(
            f"Spot-check gate failed: book={book_ok}/{len(book_spot)} (min {min_book_ok}/{len(book_spot)}), "
            f"unanswerable={unans_rate:.1%} (min 100%)."
        )

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"review_pre_apply_{ts}.csv"
    save_review_csv(csv_path, fieldnames, rows, backup_path=backup_path)

    bad_ids = {r["id"] for r in bad_rows}
    applied = 0
    for r in rows:
        if is_decided(r):
            continue
        rid = r["id"]
        if rid in bad_ids:
            r["review_status"] = "ok"
            r["keep"] = "no"
            r["my_notes"] = "auto-triaged + spot-checked (rejected in spot-check)"
        else:
            dec = (r.get("proposed_decision") or "").strip().lower()
            r["review_status"] = "ok"
            r["keep"] = "yes" if dec == "accept" else "no"
            r["my_notes"] = "auto-triaged + spot-checked"
        applied += 1

    save_review_csv(csv_path, fieldnames, rows, backup_path=None)

    meta_out = {
        "spot_check_total": len(spot_rows),
        "spot_check_ok": book_ok + unans_ok,
        "book_checked": len(book_spot),
        "book_ok": book_ok,
        "unanswerable_checked": len(unans_spot),
        "unanswerable_ok": unans_ok,
        "bad_rejected_ids": sorted(bad_ids),
        "applied_rows": applied,
        "timestamp": datetime.datetime.now().isoformat(),
    }
    review_meta_path.parent.mkdir(parents=True, exist_ok=True)
    review_meta_path.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    con.print(f"[green]Applied proposals to {applied} rows[/green] in {csv_path} (backup: {backup_path})")
    con.print(f"[green]Stored spot-check stats:[/green] {review_meta_path}")
    if bad_rows:
        bad_by_cat = Counter((r.get("category") or "").strip() for r in bad_rows)
        for cat, cnt in bad_by_cat.items():
            cands = replacements.get(cat, [])[: max(3, cnt * 2)]
            con.print(
                f"[yellow]{cnt} '{cat}' row(s) marked bad and rejected ({', '.join(r['id'] for r in bad_rows if r['category']==cat)}). "
                f"Needs {cnt} replacement(s). Next-best candidates for manual review:[/yellow]"
            )
            for c in cands:
                con.print(f"  - {c['id']}: {c['question'][:90]} ({c.get('proposed_reason', '')})")
    render_summary_table(con, rows)
    return meta_out


def apply_spot_check_2(
    *,
    csv_path: Path = DEFAULT_REVIEW_CSV,
    spot_check_2_path: Path = DEFAULT_SPOT_CHECK_2_CSV,
    dataset_jsonl_path: Path = DEFAULT_DATASET_JSONL,
    meta_path: Path = DEFAULT_META_JSON,
    review_meta_path: Path = DEFAULT_REVIEW_META_JSON,
    backup_dir: Path = DEFAULT_BACKUP_DIR,
    console_obj: Console | None = None,
) -> dict[str, Any]:
    """Validate `spot_check_2.csv`, drop `bad` rows in `review.csv`, rebuild `dataset.jsonl`, and update `review_meta.json`."""
    from evals.dataset import import_review_csv

    con = console_obj or Console()
    if not spot_check_2_path.exists():
        raise FileNotFoundError(f"Second spot-check CSV not found: {spot_check_2_path}")

    with spot_check_2_path.open("r", encoding="utf-8-sig", newline="") as fh:
        spot2_rows = list(csv.DictReader(fh))
    if not spot2_rows:
        raise ValueError(f"Second spot-check CSV has no rows: {spot_check_2_path}")

    missing = [r["id"] for r in spot2_rows if not (r.get("my_verdict") or "").strip()]
    if missing:
        raise ValueError(
            f"Refusing to apply spot_check_2: {len(missing)} row(s) lack `my_verdict`: {', '.join(missing[:10])}"
        )

    invalid = [
        (r["id"], r.get("my_verdict"))
        for r in spot2_rows
        if (r.get("my_verdict") or "").strip().lower() not in {"ok", "bad"}
    ]
    if invalid:
        raise ValueError(f"Invalid my_verdict values in spot_check_2.csv: {invalid[:5]}")

    fieldnames, rows = load_review_csv(csv_path)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"review_pre_spot2_{ts}.csv"
    save_review_csv(csv_path, fieldnames, rows, backup_path=backup_path)

    verdict_map = {r["id"]: r for r in spot2_rows}
    bad_ids: list[str] = []
    ok_ids: list[str] = []
    for row in rows:
        rid = row["id"]
        if rid not in verdict_map:
            continue
        srow = verdict_map[rid]
        v = (srow.get("my_verdict") or "").strip().lower()
        note = (srow.get("my_note") or "").strip()
        row["review_status"] = "ok"
        if v == "bad":
            row["keep"] = "no"
            row["my_notes"] = f"spot-check-2: bad ({note})" if note else "spot-check-2: bad"
            bad_ids.append(rid)
        else:
            row["keep"] = "yes"
            row["my_notes"] = f"spot-check-2: ok ({note})" if note else "spot-check-2: ok"
            ok_ids.append(rid)

    save_review_csv(csv_path, fieldnames, rows, backup_path=None)

    dataset_counts = import_review_csv(
        csv_path,
        dataset_jsonl_path,
        meta_path,
        dev_ratio=0.30,
        seed=42,
    )

    dataset_recs = [
        json.loads(line)
        for line in dataset_jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_cat_split = Counter((r["category"], r["split"]) for r in dataset_recs)
    by_chapter = Counter((r.get("chapter") or "(none)") for r in dataset_recs if r["category"] == "book")

    existing_meta: dict[str, Any] = {}
    if review_meta_path.exists():
        existing_meta = json.loads(review_meta_path.read_text(encoding="utf-8"))

    existing_meta["second_spot_check"] = {
        "checked": len(spot2_rows),
        "ok": len(ok_ids),
        "bad": len(bad_ids),
        "bad_ids": sorted(bad_ids),
        "timestamp": datetime.datetime.now().isoformat(),
    }
    existing_meta["final_dataset_counts"] = dataset_counts
    review_meta_path.parent.mkdir(parents=True, exist_ok=True)
    review_meta_path.write_text(json.dumps(existing_meta, indent=2), encoding="utf-8")

    con.print(
        f"[green]Applied spot-check 2 ({len(ok_ids)} ok, {len(bad_ids)} bad -> dropped).[/green] "
        f"Rebuilt {dataset_jsonl_path} ({dataset_counts['total']} total rows)."
    )

    split_tbl = Table(title="Final Dataset Counts (Category x Split)")
    split_tbl.add_column("Category", style="bold")
    split_tbl.add_column("dev", justify="right")
    split_tbl.add_column("test", justify="right")
    split_tbl.add_column("Total", justify="right")
    for cat in ("book", "web", "unanswerable"):
        d = by_cat_split[(cat, "dev")]
        t = by_cat_split[(cat, "test")]
        split_tbl.add_row(cat, str(d), str(t), str(d + t))
    split_tbl.add_row("Total", str(dataset_counts["dev"]), str(dataset_counts["test"]), str(dataset_counts["total"]), style="bold")
    con.print(split_tbl)

    ch_tbl = Table(title="Kept Book Questions per Chapter")
    ch_tbl.add_column("Chapter", style="bold")
    ch_tbl.add_column("Kept", justify="right")
    for ch, cnt in sorted(by_chapter.items()):
        ch_tbl.add_row(ch, str(cnt))
    con.print(ch_tbl)

    return {
        "second_spot_check": existing_meta["second_spot_check"],
        "dataset_counts": dataset_counts,
        "by_chapter": dict(by_chapter),
    }


def main() -> int:
    """CLI entry point for `evals/review_cli.py`."""
    parser = argparse.ArgumentParser(description="Interactive terminal reviewer for evals/review.csv")
    parser.add_argument("--csv", type=Path, default=DEFAULT_REVIEW_CSV)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META_JSON)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_JSONL)
    parser.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP_DIR)
    parser.add_argument("--spot-check", type=Path, default=DEFAULT_SPOT_CHECK_CSV)
    parser.add_argument("--spot-check-2", type=Path, default=DEFAULT_SPOT_CHECK_2_CSV)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_JSONL)
    parser.add_argument("--review-meta", type=Path, default=DEFAULT_REVIEW_META_JSON)
    parser.add_argument(
        "--apply-proposals",
        action="store_true",
        help="Validate spot_check.csv and apply triage proposals to undecided rows.",
    )
    parser.add_argument(
        "--apply-spot-check-2",
        action="store_true",
        help="Apply evals/spot_check_2.csv verdicts, drop bad rows, rebuild dataset.jsonl, and update review_meta.json.",
    )
    args = parser.parse_args()

    if args.apply_proposals:
        apply_proposals(
            csv_path=args.csv,
            spot_check_path=args.spot_check,
            review_meta_path=args.review_meta,
            backup_dir=args.backup_dir,
        )
        return 0

    if args.apply_spot_check_2:
        apply_spot_check_2(
            csv_path=args.csv,
            spot_check_2_path=args.spot_check_2,
            dataset_jsonl_path=args.dataset,
            meta_path=args.meta,
            review_meta_path=args.review_meta,
            backup_dir=args.backup_dir,
        )
        return 0

    run_review(
        csv_path=args.csv,
        meta_path=args.meta,
        chunks_path=args.chunks,
        backup_dir=args.backup_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
