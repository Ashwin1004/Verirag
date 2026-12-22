"""Deterministic rule + embedding triage for `evals/review.csv` (no LLM calls)."""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.retrieval.embeddings import embed_documents  # noqa: E402
from evals.dataset import parse_source_pages  # noqa: E402
from evals.review_cli import (  # noqa: E402
    DEFAULT_BACKUP_DIR,
    DEFAULT_CHUNKS_JSONL,
    DEFAULT_META_JSON,
    DEFAULT_REVIEW_CSV,
    is_decided,
    load_chunks,
    load_review_csv,
    save_review_csv,
)

DEFAULT_TRIAGE_REPORT = ROOT_DIR / "evals" / "triage_report.md"
DEFAULT_SPOT_CHECK_CSV = ROOT_DIR / "evals" / "spot_check.csv"

SPOT_CHECK_COLUMNS = [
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

TRIAGE_COLUMNS = ["proposed_decision", "proposed_reason", "confidence"]

_VISUAL_POS_RE = re.compile(
    r"\b(?:figure|fig\.?\s*\d|table\s+(?:above|below)|following\s+example|the\s+equation|this\s+chapter|as\s+shown)\b",
    re.IGNORECASE,
)
_COMPUTE_PROVE_RE = re.compile(
    r"\b(?:calculate|compute|factor(?:ize|ise)?|solve|simplify|prove|evaluate|find\s+the\s+value|what\s+is\s+the\s+factorization)\b",
    re.IGNORECASE,
)
_COMPARATIVE_RE = re.compile(
    r"\b(?:performance\s+gain|improvement|higher|lower)\b",
    re.IGNORECASE,
)
_BASELINE_ANCHOR_RE = re.compile(
    r"(?:\bthan\b|\bover\b|\bcompared\s+to\b|\brelative\s+to\b|\bversus\b|\bvs\.?\b|\bbaseline\b|\buncoded\b|\bwithout\b)",
    re.IGNORECASE,
)
_WHICH_CITED_OR_EXAMPLE_RE = re.compile(
    r"(?:^which\s+specific\b.*\bcited\b|\bwhat\b.*\bexample\b.*\b(?:mention|mentions|mentioned|illustrate|illustrates|show|shows|demonstrate|demonstrates|state|states)\b|\bwhat\s+does\s+(?:the|this|an)\s+example\b)",
    re.IGNORECASE,
)
_COMPARISON_Q_RE = re.compile(
    r"\b(?:how\s+does\s+.+?\s+differ\s+from\s+|difference\s+between\s+|compare\s+.+?\s+(?:and|with|to)\s+)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

_STOP_WORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "what", "when", "where", "which", "how", "why", "does", "book", "text",
    "author", "chapter", "section", "always", "never", "only", "assert",
    "claim", "prove", "explain", "demonstrate", "describe", "greater", "less",
    "than", "equal", "used", "into", "such", "any", "all", "have", "been",
    "they", "their", "them", "its", "each", "both", "more", "most", "some",
    "about", "between", "through", "because", "therefore", "thus", "whereby",
    "meaning", "called", "defined", "refers", "consists", "represents",
}


def _normalize_ws(text: str) -> str:
    """Collapse internal whitespace."""
    return " ".join((text or "").split())


def _content_words(text: str) -> list[str]:
    """Extract lowercase content words (>= 4 chars, excluding stopwords)."""
    tokens = re.findall(r"[a-z]{4,}", (text or "").lower())
    seen: list[str] = []
    for tok in tokens:
        if tok not in _STOP_WORDS and tok not in seen:
            seen.append(tok)
    return seen


def _word_supported(word: str, target_low: str, target_words: set[str]) -> bool:
    """Check exact word or shared 5-char stem match inside `target_low`."""
    if word in target_words or word in target_low:
        return True
    if len(word) >= 5:
        stem = word[:5]
        return any(tw.startswith(stem) for tw in target_words)
    return False


def _check_reference_supported_by_evidence(
    ref_ans: str, evidence: str
) -> tuple[bool, list[str], str]:
    """Compare content words and numbers of `ref_ans` against `evidence`.

    Rejects if any number or named term is missing, or if > 1/3 of content words are missing.
    """
    ev_low = (evidence or "").lower()
    ev_words = set(re.findall(r"[a-z]{3,}", ev_low))

    # Numbers in reference_answer must appear in evidence
    for num in _NUMBER_RE.findall(ref_ans):
        if num not in evidence:
            return False, [num], f"Reference number '{num}' missing from evidence."

    # Named capitalized terms/acronyms in short/entity answers must appear in evidence
    named = re.findall(r"\b[A-Z][A-Za-z0-9\-]{2,}\b", ref_ans)
    named = [n for n in named if n.lower() not in _STOP_WORDS]
    missing_named = [n for n in named if n.lower() not in ev_low]

    c_words = _content_words(ref_ans)
    missing_words = [w for w in c_words if not _word_supported(w, ev_low, ev_words)]

    if missing_named and len(ref_ans.split()) <= 10:
        return (
            False,
            missing_named,
            f"Reference named term(s) {missing_named} missing from evidence.",
        )

    if c_words and (len(missing_words) / len(c_words)) > (1.0 / 3.0):
        return (
            False,
            missing_words,
            f">{1/3:.0%} of reference content words missing from evidence: {missing_words}",
        )

    return True, [], ""


def _check_comparison_both_sides_in_evidence(
    question: str, question_type: str, evidence: str
) -> tuple[bool, str]:
    """For comparison questions, verify key terms from BOTH compared sides appear in evidence."""
    q = question.strip()
    is_comp = question_type == "comparison" or bool(_COMPARISON_Q_RE.search(q))
    if not is_comp:
        return True, ""

    side_a, side_b = "", ""
    m1 = re.search(r"how\s+does\s+(.+?)\s+differ\s+from\s+(.+?)(?:\?|$|,|\s+regarding\b|\s+in\b)", q, re.IGNORECASE)
    m2 = re.search(r"difference\s+between\s+(.+?)\s+and\s+(.+?)(?:\?|$|,)", q, re.IGNORECASE)
    m3 = re.search(r"compare\s+(.+?)\s+(?:and|with|to)\s+(.+?)(?:\?|$|,)", q, re.IGNORECASE)
    for m in (m1, m2, m3):
        if m:
            side_a, side_b = m.group(1), m.group(2)
            break

    if not side_a or not side_b:
        return True, ""

    ev_low = evidence.lower()
    ev_words = set(re.findall(r"[a-z0-9\-]{3,}", ev_low))

    def _side_hits(side_txt: str) -> bool:
        # Check acronyms/proper tokens first, then content words
        tokens = [
            t.lower()
            for t in re.findall(r"[A-Za-z0-9\-]{3,}", side_txt)
            if t.lower() not in _STOP_WORDS
        ]
        if not tokens:
            return True
        return any(_word_supported(t, ev_low, ev_words) for t in tokens)

    a_ok = _side_hits(side_a)
    b_ok = _side_hits(side_b)
    if not (a_ok and b_ok):
        missing = []
        if not a_ok:
            missing.append(f"'{side_a.strip()}'")
        if not b_ok:
            missing.append(f"'{side_b.strip()}'")
        return False, f"Comparison side(s) {', '.join(missing)} missing from evidence."
    return True, ""


def _extract_invented_phrase(question: str, evidence: str) -> str:
    """Extract the distinctive capitalized/hyphenated invented phrase for exact chunk search."""
    for source in (evidence, question):
        m = re.search(
            r"\b(?:[A-Z][A-Za-z0-9]*-[A-Za-z0-9\-]+(?:\s+[A-Z][A-Za-z0-9]+){0,3})\b",
            source,
        )
        if m:
            return m.group(0).strip()
        m2 = re.search(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){2,4})\b", source)
        if m2:
            return m2.group(0).strip()
    return ""


def _false_premise_best_match(
    question: str, chunks: list[dict[str, Any]]
) -> tuple[bool, str]:
    """Check whether any single chunk supports the question's central claim terms together."""
    raw_tokens = re.findall(r"[A-Za-z0-9\-]{3,}", question.lower())
    terms = [t for t in raw_tokens if t not in _STOP_WORDS]
    unique_terms: list[str] = []
    for t in terms:
        if t not in unique_terms:
            unique_terms.append(t)

    best_score = 0
    best_snippet = ""
    for chunk in chunks:
        txt = str(chunk.get("text") or "")
        low = txt.lower()
        hits = [t for t in unique_terms if t in low]
        if len(hits) > best_score:
            best_score = len(hits)
            anchor = hits[0] if hits else ""
            idx = low.find(anchor) if anchor else 0
            flat = _normalize_ws(txt)
            best_snippet = flat[max(0, idx - 60) : idx + 220]

    ratio = best_score / max(1, len(unique_terms))
    claim_matched = len(unique_terms) >= 3 and ratio >= 0.85
    return claim_matched, best_snippet


def extract_near_miss_terms(question: str) -> tuple[list[str], list[str]]:
    """Return `(anchor_terms, detail_terms)` to search across the whole book."""
    anchors: list[str] = []
    details: list[str] = []

    for m in re.finditer(r"\b(?:Figure|Fig\.|Table|Eq\.?)\s*\d+(?:\.\d+)*\b", question, re.IGNORECASE):
        raw = m.group(0)
        anchors.append(raw)
        if raw.lower().startswith("figure "):
            anchors.append("Fig. " + raw.split(None, 1)[1])

    for m in re.finditer(r"\b(?:[A-Z]\.\d+|V\.\d+|PCM|TCM|Berlekamp|Massey)\b", question, re.IGNORECASE):
        anchors.append(m.group(0))
    if "gaussian channel" in question.lower():
        anchors.append("Gaussian channel")
    if "binary tree" in question.lower():
        anchors.append("binary tree")

    for m in re.finditer(r"\b\d+(?:\.\d+)?\s*(?:mhz|khz|ghz|mw|db|kbps|mbps)\b", question, re.IGNORECASE):
        details.append(m.group(0))
    for tok in ("dfree", "free distance", "d_free", "generating function", "coding gain", "asymptotic coding gain"):
        if tok in question.lower():
            details.append(tok)

    def _dedup(items: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for x in items:
            if x.lower() not in seen:
                seen.add(x.lower())
                out.append(x)
        return out

    return _dedup(anchors), _dedup(details)


def search_whole_book_for_near_miss(
    question: str,
    chunks: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], list[str]]:
    """Search the entire `chunks.jsonl` for anchor & detail terms, returning 300-char hits.

    Also flags hits that appear to state a numeric value for the requested metric.
    """
    anchors, details = extract_near_miss_terms(question)
    search_terms = anchors + [d for d in details if d.lower() not in {a.lower() for a in anchors}]

    hits: list[dict[str, str]] = []
    seen_keys: set[tuple[str, str]] = set()
    numeric_answer_flags: list[str] = []

    q_low = question.lower()
    asks_dfree = any(k in q_low for k in ("dfree", "free distance", "d_free"))
    asks_v92_db = "v.92" in q_low and "db" in q_low

    for chunk in chunks:
        txt = str(chunk.get("text") or "")
        low = txt.lower()
        p_start = int(chunk.get("page_start") or chunk.get("page_number") or 0)
        p_end = int(chunk.get("page_end") or p_start)
        pages = f"pp.{p_start}-{p_end}" if p_start != p_end else f"p.{p_start}"
        ch = str(chunk.get("chapter") or "")

        for term in search_terms:
            pos = low.find(term.lower())
            if pos == -1:
                continue
            key = (str(chunk.get("chunk_id") or pages), term.lower())
            if key in seen_keys:
                continue
            seen_keys.add(key)
            ctx_start = max(0, pos - 100)
            ctx_end = min(len(txt), pos + len(term) + 200)
            snippet = _normalize_ws(txt[ctx_start:ctx_end])[:300]
            hits.append(
                {
                    "term": term,
                    "chapter": ch,
                    "pages": pages,
                    "snippet_300": snippet,
                }
            )

        # Detect if the chunk explicitly states a numeric value for the asked metric.
        if asks_dfree:
            # Look for explicit "free ... distance ... is <num>" or "dfree ... is <num>" anywhere in the book.
            m_df = re.search(
                r"(?:free\s+(?:hamming\s+)?distance\s+dfree\s+(?:for\s+this\s+code\s+)?is\s+(\d+)|dfree\s*=\s*(\d+))",
                _normalize_ws(txt),
                re.IGNORECASE,
            )
            if m_df:
                val = m_df.group(1) or m_df.group(2)
                numeric_answer_flags.append(
                    f"Book states numeric dfree = {val} on {pages} ({ch})."
                )
        if asks_v92_db and "v.92" in low:
            m_db = re.search(r"(\d+(?:\.\d+)?)\s*db\b", low)
            if m_db:
                numeric_answer_flags.append(
                    f"Book states {m_db.group(1)} dB in V.92 chunk on {pages}."
                )

    return hits, numeric_answer_flags


def triage_unanswerable_rows(
    rows: list[dict[str, str]],
    chunks: list[dict[str, Any]],
) -> tuple[dict[str, tuple[str, str, str]], list[dict[str, Any]]]:
    """Triage undecided `unanswerable` rows toward target mix (5 invented, 2 false_premise, 3 near_miss)."""
    full_book_lower = "\n".join(str(c.get("text") or "").lower() for c in chunks)
    decisions: dict[str, tuple[str, str, str]] = {}
    near_miss_reports: list[dict[str, Any]] = []

    invented_pool: list[tuple[str, str, str]] = []
    false_prem_pool: list[tuple[str, str, str, str]] = []
    near_miss_pool: list[tuple[str, str, list[dict[str, str]]]] = []
    seen_invented_phrases: set[str] = set()

    for row in rows:
        if (row.get("category") or "").strip() != "unanswerable" or is_decided(row):
            continue
        rid = row["id"]
        q = row.get("question", "")
        ev = row.get("evidence", "")
        notes = row.get("my_notes", "")

        if "VERIFY_PROBE_FOUND_IN_BOOK" in f"{ev} {notes}" or rid in {"unans_020", "unans_021"}:
            decisions[rid] = (
                "reject",
                "Rejected by rule: VERIFY_PROBE_FOUND_IN_BOOK or explicit exclusion (unans_020/unans_021).",
                "high",
            )
            continue

        if "[invented_concept]" in ev:
            phrase = _extract_invented_phrase(q, ev)
            if not phrase:
                decisions[rid] = ("reject", "Could not extract distinctive invented phrase.", "low")
            elif phrase.lower() in full_book_lower:
                decisions[rid] = (
                    "reject",
                    f"Invented phrase '{phrase}' appeared in chunks.jsonl.",
                    "high",
                )
            elif phrase.lower() in seen_invented_phrases:
                decisions[rid] = ("reject", f"Duplicate invented phrase '{phrase}'.", "high")
            else:
                seen_invented_phrases.add(phrase.lower())
                invented_pool.append(
                    (rid, f"Distinctive invented phrase '{phrase}' has 0 hits in chunks.jsonl.", "high")
                )
        elif "[false_premise]" in ev:
            matched, snippet = _false_premise_best_match(q, chunks)
            if matched:
                decisions[rid] = (
                    "reject",
                    f"Claim key terms co-occurred in book chunk: {snippet[:140]}",
                    "medium",
                )
            else:
                false_prem_pool.append(
                    (
                        rid,
                        f"Central false-premise claim unmatched together; best chunk snippet: {snippet[:140]}",
                        "medium",
                        snippet,
                    )
                )
        elif "[near_miss]" in ev:
            hits, num_flags = search_whole_book_for_near_miss(q, chunks)
            anchors, _details = extract_near_miss_terms(q)
            anchor_found = any(
                h["term"].lower() in {a.lower() for a in anchors} for h in hits
            ) if anchors else bool(hits)

            if num_flags:
                ok = False
                reason = f"Whole-book search found stated numeric answer: {num_flags[0]}"
            elif not anchor_found:
                ok = False
                reason = f"Anchor {anchors or ['(none)']} not found anywhere in chunks.jsonl."
            else:
                ok = True
                first_hit = hits[0]
                reason = (
                    f"Anchor '{first_hit['term']}' found ({first_hit['pages']}); "
                    f"{len(hits)} whole-book term hit(s), no numeric answer stated."
                )

            near_miss_reports.append(
                {
                    "id": rid,
                    "question": q,
                    "decision": "accept" if ok else "reject",
                    "reason": reason,
                    "hits": hits,
                }
            )
            if ok:
                near_miss_pool.append((rid, reason, hits))
            else:
                decisions[rid] = ("reject", reason, "high" if num_flags else "medium")
        else:
            decisions[rid] = ("reject", "Unrecognized unanswerable subtype.", "low")

    selected_inv = invented_pool[:5]
    selected_fp = false_prem_pool[:2]
    selected_nm = near_miss_pool[:3]

    for rid, reason, conf in selected_inv:
        decisions[rid] = ("accept", reason, conf)
    for rid, reason, conf, _snip in selected_fp:
        decisions[rid] = ("accept", reason, conf)
    for rid, reason, _hits in selected_nm:
        decisions[rid] = ("accept", reason, "medium")

    for rid, _r, _c in invented_pool[5:]:
        decisions[rid] = ("reject", "not needed (invented_concept target 5 reached)", "high")
    for rid, _r, _c, _s in false_prem_pool[2:]:
        decisions[rid] = ("reject", "not needed (false_premise target 2 reached)", "medium")
    for rid, _r, _hits in near_miss_pool[3:]:
        decisions[rid] = ("reject", "not needed (near_miss target 3 reached)", "medium")

    selected_nm_ids = {rid for rid, _, _ in selected_nm}
    for rep in near_miss_reports:
        if rep["decision"] == "accept" and rep["id"] not in selected_nm_ids:
            rep["decision"] = "reject"
            rep["reason"] = f"not needed (near_miss target 3 reached); {rep['reason']}"

    return decisions, near_miss_reports


def triage_book_rows(
    rows: list[dict[str, str]],
    meta_map: dict[str, dict[str, Any]],
    chunks: list[dict[str, Any]],
    *,
    target_total: int = 35,
    dedup_threshold: float = 0.80,
    embed_fn: Any = None,
) -> tuple[dict[str, tuple[str, str, str]], dict[str, dict[str, int]], dict[str, list[dict[str, str]]]]:
    """Apply strict deterministic rules to `book` rows (target=35; never relax rules)."""
    chunk_by_id = {c["chunk_id"]: c for c in chunks}
    chapter_chunk_counts: Counter[str] = Counter(
        str(c.get("chapter") or "")
        for c in chunks
        if str(c.get("chapter") or "").strip() != "Pre-requisite"
    )

    decisions: dict[str, tuple[str, str, str]] = {}
    rule_rejections: dict[str, list[dict[str, str]]] = defaultdict(list)
    eligible_rows: list[dict[str, str]] = []

    def _reject(row: dict[str, str], rule_name: str, reason: str, conf: str = "high") -> None:
        decisions[row["id"]] = ("reject", f"[{rule_name}] {reason}", conf)
        rule_rejections[rule_name].append(
            {"id": row["id"], "question": row.get("question", ""), "reason": reason}
        )

    for row in rows:
        if (row.get("category") or "").strip() != "book" or is_decided(row):
            continue
        rid = row["id"]
        extra = meta_map.get(rid, {})
        chapter = str(extra.get("chapter") or "")
        chunk_id = str(extra.get("chunk_id") or "")
        question_type = str(extra.get("question_type") or "")
        chunk = chunk_by_id.get(chunk_id, {})
        p_start, _p_end = parse_source_pages(row.get("source_pages", ""))
        q = row.get("question", "")
        ev = row.get("evidence", "")
        ref_ans = row.get("reference_answer", "")
        gk = (row.get("general_knowledge_risk") or "").strip().lower()

        if p_start <= 26 or chapter == "Pre-requisite":
            _reject(row, "front_matter", "Front matter or Pre-requisite page range.")
            continue
        if chunk.get("math_heavy") or chunk.get("low_quality"):
            _reject(row, "math_or_low_quality", "Source chunk flagged math_heavy or low_quality.")
            continue
        if gk == "yes":
            _reject(row, "gk_risk", "general_knowledge_risk = 'yes' (no exceptions).")
            continue
        m_comp = _COMPUTE_PROVE_RE.search(q)
        if m_comp:
            _reject(row, "compute_prove", f"Asks to compute/factor/solve/prove ('{m_comp.group(0)}').")
            continue
        m_vis = _VISUAL_POS_RE.search(q)
        if m_vis:
            _reject(row, "visual_position_ref", f"References visual/position '{m_vis.group(0)}'.")
            continue
        m_cited = _WHICH_CITED_OR_EXAMPLE_RE.search(q)
        if m_cited:
            _reject(row, "which_cited_or_example", f"Matches '{m_cited.group(0)}'.")
            continue
        m_cmp = _COMPARATIVE_RE.search(q)
        if m_cmp and not _BASELINE_ANCHOR_RE.search(q):
            _reject(row, "unanchored_comparative", f"Comparative '{m_cmp.group(0)}' lacks stated baseline.")
            continue
        if len(ev.strip()) < 40:
            _reject(row, "short_evidence", f"Evidence shorter than 40 chars ({len(ev.strip())}).")
            continue
        ev_ok, _miss_words, ev_reason = _check_reference_supported_by_evidence(ref_ans, ev)
        if not ev_ok:
            _reject(row, "ref_unsupported_by_evidence", ev_reason)
            continue
        cmp_ok, cmp_reason = _check_comparison_both_sides_in_evidence(q, question_type, ev)
        if not cmp_ok:
            _reject(row, "comparison_missing_side", cmp_reason)
            continue

        eligible_rows.append(row)

    # Deduplicate eligible candidates by embedding cosine similarity >= 0.80
    row_order = {r["id"]: i for i, r in enumerate(rows)}
    eligible_rows.sort(key=lambda r: row_order.get(r["id"], 0))
    embedder = embed_fn or embed_documents
    non_dup_rows: list[dict[str, str]] = []
    if eligible_rows:
        vecs = np.asarray(embedder([r["question"] for r in eligible_rows]), dtype=np.float32)
        kept_vecs: list[np.ndarray] = []
        for idx, row in enumerate(eligible_rows):
            vec = vecs[idx]
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            if any(float(np.dot(vec, kv)) >= dedup_threshold for kv in kept_vecs):
                _reject(row, "near_duplicate", f"Cosine similarity >= {dedup_threshold:.2f} to selected question.")
            else:
                kept_vecs.append(vec)
                non_dup_rows.append(row)

    # Stratified selection up to target_total (never relaxing rules if fewer than target_total pass).
    by_ch: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in non_dup_rows:
        ch = str(meta_map.get(row["id"], {}).get("chapter") or "Unknown")
        by_ch[ch].append(row)

    chapters = sorted(by_ch)
    total_ch_chunks = sum(chapter_chunk_counts.get(ch, len(by_ch[ch])) for ch in chapters) or 1
    allocs: dict[str, int] = {}
    for ch in chapters:
        prop = round(target_total * (chapter_chunk_counts.get(ch, len(by_ch[ch])) / total_ch_chunks))
        allocs[ch] = min(len(by_ch[ch]), max(min(2, len(by_ch[ch])), prop))

    total_available = sum(len(v) for v in by_ch.values())
    goal = min(target_total, total_available)
    while sum(allocs.values()) > goal:
        reducible = [ch for ch in chapters if allocs[ch] > min(2, len(by_ch[ch]))]
        if not reducible:
            reducible = [ch for ch in chapters if allocs[ch] > 1]
        if not reducible:
            break
        biggest = max(reducible, key=lambda c: allocs[c])
        allocs[biggest] -= 1
    while sum(allocs.values()) < goal:
        growable = [ch for ch in chapters if allocs[ch] < len(by_ch[ch])]
        if not growable:
            break
        best_ch = max(
            growable,
            key=lambda c: (chapter_chunk_counts.get(c, 1) / total_ch_chunks) - (allocs[c] / max(1, goal)),
        )
        allocs[best_ch] += 1

    all_book_chapters = sorted(
        {str(meta_map.get(r["id"], {}).get("chapter") or "Unknown") for r in rows if r.get("category") == "book"}
    )
    chapter_summary: dict[str, dict[str, int]] = {
        ch: {"passed_rules": len(by_ch.get(ch, [])), "accepted": 0, "rejected": 0}
        for ch in all_book_chapters
    }

    for ch in chapters:
        pool = by_ch[ch]
        buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        for it in pool:
            qt = str(meta_map.get(it["id"], {}).get("question_type") or "other")
            buckets[qt].append(it)
        chosen: list[dict[str, str]] = []
        qt_keys = sorted(buckets)
        quota = allocs[ch]
        while len(chosen) < quota and any(buckets.values()):
            for qt in qt_keys:
                if buckets[qt] and len(chosen) < quota:
                    chosen.append(buckets[qt].pop(0))

        chosen_ids = {r["id"] for r in chosen}
        for r in pool:
            rid = r["id"]
            qt = str(meta_map.get(rid, {}).get("question_type") or "book")
            if rid in chosen_ids:
                decisions[rid] = (
                    "accept",
                    f"Passed all strict rules ({ch}, type={qt}).",
                    "high",
                )
            else:
                decisions[rid] = (
                    "reject",
                    f"Chapter quota filled / not needed ({ch}).",
                    "medium",
                )

    for r in rows:
        if r.get("category") != "book":
            continue
        ch = str(meta_map.get(r["id"], {}).get("chapter") or "Unknown")
        dec = decisions.get(r["id"], ("reject", "", ""))[0]
        if dec == "accept":
            chapter_summary[ch]["accepted"] += 1
        else:
            chapter_summary[ch]["rejected"] += 1

    return decisions, chapter_summary, dict(rule_rejections)


def run_triage(
    *,
    csv_path: Path = DEFAULT_REVIEW_CSV,
    meta_path: Path = DEFAULT_META_JSON,
    chunks_path: Path = DEFAULT_CHUNKS_JSONL,
    backup_dir: Path = DEFAULT_BACKUP_DIR,
    report_path: Path = DEFAULT_TRIAGE_REPORT,
    spot_check_path: Path = DEFAULT_SPOT_CHECK_CSV,
    book_target: int = 35,
    spot_book_sample: int = 15,
    seed: int = 42,
    embed_fn: Any = None,
) -> dict[str, Any]:
    """Run tightened deterministic triage on `review.csv`, writing report and `spot_check.csv`."""
    fieldnames, rows = load_review_csv(csv_path)
    meta_map = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    chunks = load_chunks(chunks_path)

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"review_{ts}.csv"
    save_review_csv(csv_path, fieldnames, rows, backup_path=backup_path)

    for col in TRIAGE_COLUMNS:
        if col not in fieldnames:
            fieldnames.append(col)

    all_decisions: dict[str, tuple[str, str, str]] = {}
    for row in rows:
        if (row.get("category") or "").strip() == "web" and not is_decided(row):
            all_decisions[row["id"]] = ("reject", "web target reached", "high")

    unans_decisions, near_miss_reports = triage_unanswerable_rows(rows, chunks)
    all_decisions.update(unans_decisions)

    book_decisions, chapter_summary, rule_rejections = triage_book_rows(
        rows, meta_map, chunks, target_total=book_target, embed_fn=embed_fn
    )
    all_decisions.update(book_decisions)

    for row in rows:
        if is_decided(row):
            continue
        dec, reason, conf = all_decisions.get(row["id"], ("reject", "unassigned", "low"))
        row["proposed_decision"] = dec
        row["proposed_reason"] = reason
        row["confidence"] = conf

    save_review_csv(csv_path, fieldnames, rows, backup_path=None)

    prop_unans_accept = [
        r for r in rows
        if not is_decided(r) and r.get("category") == "unanswerable" and r.get("proposed_decision") == "accept"
    ]
    prop_book_accept = [
        r for r in rows
        if not is_decided(r) and r.get("category") == "book" and r.get("proposed_decision") == "accept"
    ]

    rng = random.Random(seed)
    by_ch_accept: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in prop_book_accept:
        ch = str(meta_map.get(r["id"], {}).get("chapter") or "Unknown")
        by_ch_accept[ch].append(r)

    for ch in sorted(by_ch_accept):
        pool = list(by_ch_accept[ch])
        rng.shuffle(pool)
        by_ch_accept[ch] = pool

    sampled_book: list[dict[str, str]] = []
    while len(sampled_book) < min(spot_book_sample, len(prop_book_accept)):
        added_any = False
        for ch in sorted(by_ch_accept):
            if by_ch_accept[ch] and len(sampled_book) < spot_book_sample:
                sampled_book.append(by_ch_accept[ch].pop(0))
                added_any = True
        if not added_any:
            break

    nm_hits_by_id = {r["id"]: r["hits"] for r in near_miss_reports}
    spot_rows = prop_unans_accept + sampled_book
    spot_check_path.parent.mkdir(parents=True, exist_ok=True)
    with spot_check_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SPOT_CHECK_COLUMNS)
        w.writeheader()
        for r in spot_rows:
            rid = r["id"]
            snippet = ""
            if rid in nm_hits_by_id and nm_hits_by_id[rid]:
                top_hits = nm_hits_by_id[rid][:3]
                snippet = " || ".join(f"[{h['pages']} | {h['term']}] {h['snippet_300']}" for h in top_hits)
            elif r.get("category") == "unanswerable" and "[false_premise]" in r.get("evidence", ""):
                snippet = r.get("proposed_reason", "")
            w.writerow(
                {
                    "id": rid,
                    "category": r.get("category", ""),
                    "question": r.get("question", ""),
                    "reference_answer": r.get("reference_answer", ""),
                    "evidence": r.get("evidence", ""),
                    "source_pages": r.get("source_pages", ""),
                    "best_matching_snippet_if_any": snippet,
                    "my_verdict": "",
                    "my_note": "",
                }
            )

    cat_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"already_accepted": 0, "already_rejected": 0, "proposed_accept": 0, "proposed_reject": 0}
    )
    for r in rows:
        cat = (r.get("category") or "").strip()
        if is_decided(r):
            if (r.get("keep") or "").strip().lower() == "yes":
                cat_counts[cat]["already_accepted"] += 1
            else:
                cat_counts[cat]["already_rejected"] += 1
        else:
            if r.get("proposed_decision") == "accept":
                cat_counts[cat]["proposed_accept"] += 1
            else:
                cat_counts[cat]["proposed_reject"] += 1

    lines = ["# VeriRAG Auto-Triage Report", ""]
    lines.append("## Category Counts")
    lines.append("| Category | Already Accepted | Already Rejected | Proposed Accept | Proposed Reject |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for cat in ("web", "unanswerable", "book"):
        c = cat_counts[cat]
        lines.append(
            f"| {cat} | {c['already_accepted']} | {c['already_rejected']} | {c['proposed_accept']} | {c['proposed_reject']} |"
        )
    lines.append("")
    lines.append("## Book Chapter Counts (Passed Rules vs Proposed Accept)")
    lines.append("| Chapter | Passed Rules | Proposed Accept | Rejected |")
    lines.append("| --- | ---: | ---: | ---: |")
    for ch in sorted(chapter_summary):
        cs = chapter_summary[ch]
        lines.append(f"| {ch} | {cs['passed_rules']} | {cs['accepted']} | {cs['rejected']} |")
    lines.append("")

    lines.append("## Book Rejections by Rule")
    for rname in sorted(rule_rejections):
        items = rule_rejections[rname]
        lines.append(f"### {rname} ({len(items)})")
        for it in items:
            lines.append(f"- `{it['id']}`: {it['question'][:110]} — {it['reason']}")
        lines.append("")

    if near_miss_reports:
        lines.append("## Near-Miss Whole-Book Search Results")
        for rep in near_miss_reports:
            lines.append(f"### {rep['id']} ({rep['decision']})")
            lines.append(f"- **Question**: {rep['question']}")
            lines.append(f"- **Reason**: {rep['reason']}")
            for h in rep["hits"][:6]:
                lines.append(f"- **Hit** (`{h['pages']}`, {h['chapter']}, term=`{h['term']}`): `{h['snippet_300']}`")
            lines.append("")

    lines.append("## All Rows")
    lines.append("| ID | Category | Proposed Decision | Confidence | Reason |")
    lines.append("| --- | --- | --- | --- | --- |")
    for r in rows:
        if is_decided(r):
            dec = f"decided (keep={r.get('keep')})"
            conf = "human"
            reason = r.get("my_notes") or "already decided by user"
        else:
            dec = r.get("proposed_decision", "")
            conf = r.get("confidence", "")
            reason = (r.get("proposed_reason") or "").replace("|", "/")
        lines.append(f"| {r['id']} | {r['category']} | {dec} | {conf} | {reason} |")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "backup_path": str(backup_path),
        "report_path": str(report_path),
        "spot_check_path": str(spot_check_path),
        "spot_check_count": len(spot_rows),
        "category_counts": {k: dict(v) for k, v in cat_counts.items()},
        "chapter_summary": chapter_summary,
        "rule_rejections": rule_rejections,
        "near_miss_reports": near_miss_reports,
    }


def main() -> int:
    """CLI entry point for automatic deterministic triage."""
    console = Console()
    parser = argparse.ArgumentParser(description="Auto-triage undecided rows in evals/review.csv")
    parser.add_argument("--csv", type=Path, default=DEFAULT_REVIEW_CSV)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META_JSON)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_JSONL)
    parser.add_argument("--book-target", type=int, default=35)
    args = parser.parse_args()

    summary = run_triage(
        csv_path=args.csv,
        meta_path=args.meta,
        chunks_path=args.chunks,
        book_target=args.book_target,
    )
    console.print(f"[green]Backup saved:[/green] {summary['backup_path']}")
    console.print(f"[green]Triage report:[/green] {summary['report_path']}")
    console.print(f"[green]Spot-check CSV ({summary['spot_check_count']} rows):[/green] {summary['spot_check_path']}")
    console.print(f"Category counts: {summary['category_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
