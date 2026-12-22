"""Deterministic evidence-gathering report for `evals/spot_check.csv` (no LLM calls)."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evals.review_cli import DEFAULT_CHUNKS_JSONL, load_chunks  # noqa: E402
from evals.triage import DEFAULT_SPOT_CHECK_CSV, parse_source_pages  # noqa: E402

DEFAULT_SPOT_CHECK_REPORT = ROOT_DIR / "evals" / "spot_check_report.md"

_GENERIC_INVENTED_WORDS = {
    "the",
    "a",
    "an",
    "of",
    "for",
    "and",
    "in",
    "on",
    "to",
    "bound",
    "decoder",
    "state",
    "machine",
    "iterative",
    "theorem",
    "cipher",
    "algorithm",
    "scheme",
    "method",
    "code",
    "codes",
}

_STOP_WORDS = {
    "a",
    "also",
    "always",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "between",
    "both",
    "by",
    "called",
    "can",
    "cannot",
    "defined",
    "denoted",
    "described",
    "did",
    "does",
    "each",
    "every",
    "for",
    "from",
    "given",
    "has",
    "have",
    "hence",
    "how",
    "in",
    "into",
    "is",
    "it",
    "its",
    "known",
    "less",
    "like",
    "may",
    "mean",
    "meaning",
    "means",
    "more",
    "most",
    "never",
    "not",
    "of",
    "on",
    "only",
    "or",
    "over",
    "provided",
    "represents",
    "same",
    "serve",
    "serves",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "therefore",
    "these",
    "they",
    "this",
    "thus",
    "to",
    "two",
    "under",
    "unlike",
    "used",
    "uses",
    "using",
    "very",
    "what",
    "when",
    "where",
    "whereas",
    "which",
    "while",
    "who",
    "why",
    "will",
    "with",
    "without",
    "would",
}

_BOOK_QUESTION_FLAG_RE = re.compile(
    r"\b(?:figure|table|above|following|this chapter|as shown|the equation)\b",
    re.IGNORECASE,
)
_BARE_PRONOUN_START_RE = re.compile(r"^\s*(?:it|they)\b", re.IGNORECASE)
_QUOTE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
    }
)


def _normalize_ws(text: str) -> str:
    """Collapse internal whitespace to single spaces."""
    return " ".join((text or "").split())


def _normalize_ws_and_quotes(text: str) -> str:
    """Normalize whitespace and quote characters only (preserving other symbols)."""
    return _normalize_ws((text or "").translate(_QUOTE_TRANSLATION))


def _format_pages(chunk: dict[str, Any]) -> str:
    """Format a chunk's page range consistently."""
    p_start = int(chunk.get("page_start") or chunk.get("page_number") or 0)
    p_end = int(chunk.get("page_end") or p_start)
    return f"pp.{p_start}-{p_end}" if p_start != p_end else f"p.{p_start}"


def _context_300(text: str, pos: int, span_len: int = 20) -> str:
    """Extract a 300-character normalized context window around `pos`."""
    start = max(0, pos - 120)
    end = min(len(text), pos + max(span_len, 1) + 180)
    return _normalize_ws(text[start:end])[:300]


def _load_spot_rows(csv_path: Path) -> list[dict[str, str]]:
    """Load rows from `spot_check.csv` using `utf-8-sig`."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Spot-check CSV not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


def _extract_invented_name(question: str, evidence: str) -> str:
    """Extract the invented concept phrase from question or evidence."""
    m = re.search(
        r"\b(?:The\s+)?([A-Z][A-Za-z0-9\-]+(?:\s+[A-Z0-9][A-Za-z0-9\-]*){1,5})\s+(?:is\s+(?:a|an)\s+|in\s+the\s+|for\s+|described\s+in\s+|used\s+in\s+)",
        f"{question} {evidence}",
    )
    if m:
        return m.group(1).strip()
    m2 = re.search(
        r"\b([A-Z][A-Za-z0-9]*(?:-[A-Z0-9][A-Za-z0-9]*)+(?:\s+[A-Z][A-Za-z0-9]+)*)",
        question,
    )
    if m2:
        return m2.group(1).strip()
    m3 = re.search(r"([A-Z][A-Za-z0-9\-]+(?:\s+[A-Z][A-Za-z0-9\-]+){1,4})", question)
    return m3.group(1).strip() if m3 else question


def _invented_token_variants(token: str) -> list[str]:
    """Build case-insensitive singular/plural and hyphen/space variants for a token."""
    low = token.lower().strip()
    variants = [low, low + "s"]
    if low.endswith(("s", "x", "z", "ch", "sh")):
        variants.append(low + "es")
    if low.endswith("s") and len(low) > 3 and not low.endswith("ss"):
        variants.append(low[:-1])
    dedup: list[str] = []
    for v in variants:
        if v and v not in dedup:
            dedup.append(v)
    return dedup


def check_invented_concept(
    row: dict[str, str],
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Search chunks for split invented-name tokens and check <=200-char co-occurrences."""
    q = row.get("question", "")
    ev = row.get("evidence", "")
    name = _extract_invented_name(q, ev)
    raw_parts = [p for p in re.split(r"[\s\-]+", name) if p]
    tokens: list[str] = []
    for part in raw_parts:
        clean = re.sub(r"[^A-Za-z0-9]", "", part).lower()
        if clean and clean not in _GENERIC_INVENTED_WORDS and clean not in tokens:
            tokens.append(clean)

    # Include adjacent hyphen/space variants for display & explicit phrase hits
    phrase_variants: list[str] = []
    if len(tokens) >= 2:
        for i in range(len(tokens) - 1):
            phrase_variants.append(f"{tokens[i]}-{tokens[i + 1]}")
            phrase_variants.append(f"{tokens[i]} {tokens[i + 1]}")

    token_patterns = {
        tok: re.compile(
            r"\b(?:" + "|".join(re.escape(v) for v in _invented_token_variants(tok)) + r")\b",
            re.IGNORECASE,
        )
        for tok in tokens
    }

    token_hits: dict[str, int] = {tok: 0 for tok in tokens}
    sample_hits: dict[str, list[dict[str, str]]] = {tok: [] for tok in tokens}
    co_hits: list[dict[str, str]] = []
    phrase_hits: list[dict[str, str]] = []

    for chunk in chunks:
        txt = str(chunk.get("text") or "")
        low = txt.lower()
        pages = _format_pages(chunk)
        ch = str(chunk.get("chapter") or "")

        for pv in phrase_variants:
            pos = low.find(pv)
            if pos != -1:
                phrase_hits.append(
                    {"term": pv, "pages": pages, "chapter": ch, "snippet_300": _context_300(txt, pos, len(pv))}
                )

        spans_by_tok: dict[str, list[tuple[int, int]]] = {}
        for tok, pat in token_patterns.items():
            matches = [m.span() for m in pat.finditer(txt)]
            if matches:
                token_hits[tok] += len(matches)
                spans_by_tok[tok] = matches
                if len(sample_hits[tok]) < 3:
                    sample_hits[tok].append(
                        {"pages": pages, "chapter": ch, "snippet_300": _context_300(txt, matches[0][0], matches[0][1] - matches[0][0])}
                    )

        found_toks = list(spans_by_tok.keys())
        if len(found_toks) >= 2:
            best_pair: tuple[str, str, int, int] | None = None
            for i in range(len(found_toks)):
                for j in range(i + 1, len(found_toks)):
                    t1, t2 = found_toks[i], found_toks[j]
                    for s1, e1 in spans_by_tok[t1]:
                        for s2, e2 in spans_by_tok[t2]:
                            dist = max(0, max(s1, s2) - min(e1, e2))
                            if dist <= 200:
                                best_pair = (t1, t2, min(s1, s2), max(e1, e2) - min(s1, s2))
                                break
                        if best_pair:
                            break
                    if best_pair:
                        break
                if best_pair:
                    break
            if best_pair:
                t1, t2, pos, slen = best_pair
                co_hits.append(
                    {
                        "pair": f"{t1} + {t2}",
                        "pages": pages,
                        "chapter": ch,
                        "snippet_300": _context_300(txt, pos, slen),
                    }
                )

    passed = len(co_hits) == 0 and len(phrase_hits) == 0 and len(tokens) > 0
    verdict = "ok" if passed else "bad"
    if passed:
        hit_summary = ", ".join(f"{t}={token_hits[t]}" for t in tokens)
        reason = f"Invented name '{name}' tokens ({hit_summary}) have 0 co-occurrences within 200 chars."
    else:
        reason = (
            f"Co-occurrence found for '{name}' ({len(co_hits)} co-hit(s), {len(phrase_hits)} phrase hit(s))."
        )

    return {
        "id": row["id"],
        "category": "unanswerable",
        "subtype": "invented_concept",
        "proposed_verdict": verdict,
        "reason": reason,
        "invented_name": name,
        "tokens": tokens,
        "phrase_variants": phrase_variants,
        "token_hits": token_hits,
        "sample_hits": sample_hits,
        "co_hits": co_hits,
        "phrase_hits": phrase_hits,
    }


def _find_proximity_hits(
    chunks: list[dict[str, Any]],
    pat_a: re.Pattern[str],
    pat_b: re.Pattern[str],
    max_dist: int,
    label: str,
) -> list[dict[str, str]]:
    """Find every chunk occurrence where `pat_a` and `pat_b` appear within `max_dist` chars."""
    hits: list[dict[str, str]] = []
    for chunk in chunks:
        txt = str(chunk.get("text") or "")
        spans_a = [m.span() for m in pat_a.finditer(txt)]
        if not spans_a:
            continue
        spans_b = [m.span() for m in pat_b.finditer(txt)]
        if not spans_b:
            continue
        pages = _format_pages(chunk)
        ch = str(chunk.get("chapter") or "")
        chunk_seen: list[int] = []
        for s1, e1 in spans_a:
            for s2, e2 in spans_b:
                dist = max(0, max(s1, s2) - min(e1, e2))
                if dist <= max_dist:
                    pos = min(s1, s2)
                    if any(abs(pos - prev) < 120 for prev in chunk_seen):
                        continue
                    chunk_seen.append(pos)
                    hits.append(
                        {
                            "label": label,
                            "pages": pages,
                            "chapter": ch,
                            "snippet_300": _context_300(txt, pos, max(e1, e2) - pos),
                        }
                    )
    return hits


def check_false_premise(
    row: dict[str, str],
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run false-premise proximity searches and flag any hit that appears to assert the claim."""
    q = row.get("question", "")
    q_low = q.lower()
    hits: list[dict[str, str]] = []
    suspect_hits: list[dict[str, str]] = []

    if "cyclic" in q_low and "convolutional" in q_low:
        pat_cyc = re.compile(r"\bcyclic(?:\s+codes?)?\b", re.IGNORECASE)
        pat_conv = re.compile(r"\bconvolutional(?:\s+codes?)?\b", re.IGNORECASE)
        pat_rel = re.compile(r"\b(?:subset|special case|sub\s*class\s+of|subclass\s+of|class of)\b", re.IGNORECASE)
        pat_code = re.compile(r"\b(?:cyclic|convolutional)\b", re.IGNORECASE)

        hits.extend(_find_proximity_hits(chunks, pat_cyc, pat_conv, 300, "cyclic near convolutional (<=300 chars)"))
        hits.extend(_find_proximity_hits(chunks, pat_rel, pat_code, 220, "subset/special case/class of near cyclic/convolutional"))

        # Does any hit actually assert cyclic is a subset/class of convolutional?
        assert_re = re.compile(
            r"cyclic\b[^.,;]{0,80}\b(?:is|are)\s+(?:a\s+)?(?:subset|special case|sub\s*class|subclass|class)\s+of\s+(?:the\s+|all\s+)?[^.,;]{0,30}\bconvolutional",
            re.IGNORECASE,
        )
        for h in hits:
            if assert_re.search(h["snippet_300"]):
                suspect_hits.append(h)

    elif "entropy" in q_low and "zero" in q_low:
        pat_ent = re.compile(r"\bentropy\b", re.IGNORECASE)
        pat_zero = re.compile(r"\bzero\b", re.IGNORECASE)
        hits.extend(_find_proximity_hits(chunks, pat_ent, pat_zero, 150, "entropy near zero (<=150 chars)"))

        # Flag if any sentence states entropy is always zero for non-deterministic sources
        always_zero_re = re.compile(
            r"entropy\b[^.]{0,100}\b(?:is\s+)?always\s+zero", re.IGNORECASE
        )
        nondet_zero_re = re.compile(
            r"(?:non-deterministic|random)\b[^.]{0,100}\bentropy\b[^.]{0,80}\bzero\b",
            re.IGNORECASE,
        )
        for h in hits:
            snip = h["snippet_300"]
            if always_zero_re.search(snip) or nondet_zero_re.search(snip):
                suspect_hits.append(h)

    passed = len(suspect_hits) == 0
    verdict = "ok" if passed else "bad"
    if passed:
        reason = f"Searched {len(hits)} proximity hit(s); none assert the false premise."
    else:
        first = suspect_hits[0]
        reason = f"Hit at {first['pages']} may assert the false premise: {first['snippet_300'][:110]}"

    return {
        "id": row["id"],
        "category": "unanswerable",
        "subtype": "false_premise",
        "proposed_verdict": verdict,
        "reason": reason,
        "hits": hits,
        "suspect_hits": suspect_hits,
    }


def check_near_miss(
    row: dict[str, str],
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Search the entire book for figure/table refs, numeric parameters, and technical terms."""
    q = row.get("question", "")
    q_low = q.lower()
    hits: list[dict[str, str]] = []
    seen: set[tuple[str, str, int]] = set()
    disqualifiers: list[str] = []

    def _add_regex_hits(label: str, pat: re.Pattern[str]) -> None:
        for chunk in chunks:
            txt = str(chunk.get("text") or "")
            pages = _format_pages(chunk)
            ch = str(chunk.get("chapter") or "")
            cid = str(chunk.get("chunk_id") or pages)
            for m in pat.finditer(txt):
                key = (label, cid, m.start() // 120)
                if key in seen:
                    continue
                seen.add(key)
                hits.append(
                    {
                        "label": label,
                        "pages": pages,
                        "chapter": ch,
                        "snippet_300": _context_300(txt, m.start(), m.end() - m.start()),
                    }
                )

    # 1. Explicit figure / table / example references
    for m in re.finditer(r"\b(?:Figure|Fig\.|Table|Example|Eq\.?)\s*\d+(?:\.\d+)*\b", q, re.IGNORECASE):
        raw = m.group(0)
        variants = [raw]
        if raw.lower().startswith("figure "):
            variants.append("Fig. " + raw.split(None, 1)[1])
        pat = re.compile(r"\b(?:" + "|".join(re.escape(v) for v in variants) + r")\b", re.IGNORECASE)
        _add_regex_hits(f"ref:{raw}", pat)

    # 2. Numeric parameters and their units
    for m in re.finditer(r"\b\d+(?:\.\d+)?\s*(?:MHz|kHz|GHz|mW|W|dB|kbps|Mbps|bits/s|b/s)\b", q, re.IGNORECASE):
        param = m.group(0)
        pat_p = re.compile(re.escape(param).replace(r"\ ", r"\s*"), re.IGNORECASE)
        _add_regex_hits(f"param:{param}", pat_p)
    for m in re.finditer(r"\b(?:MHz|kHz|GHz|mW)\b", q):
        unit = m.group(0)
        _add_regex_hits(f"unit:{unit}", re.compile(rf"\b{re.escape(unit)}\b"))

    # 3. Domain-specific technical pairs & anchors
    if "binary tree" in q_low or "fig. 1.10" in q_low or "figure 1.10" in q_low:
        _add_regex_hits("term:binary tree", re.compile(r"\bbinary tree\b", re.IGNORECASE))
        # Check if any Fig. 1.10 / binary tree hit states a concrete numeric H(X) = <val>
        for h in hits:
            if re.search(r"H\(X\)\s*=\s*\d+(?:\.\d+)?", h["snippet_300"]):
                disqualifiers.append(f"Numeric H(X) found at {h['pages']}: {h['snippet_300'][:100]}")

    if "channel capacity" in q_low or "gaussian channel" in q_low:
        hits.extend(
            _find_proximity_hits(
                chunks,
                re.compile(r"\bchannel capacity|capacity of this channel\b", re.IGNORECASE),
                re.compile(r"\b(?:bits/s|b/s|bits per second)\b", re.IGNORECASE),
                200,
                "channel capacity near bits/s",
            )
        )
        _add_regex_hits("term:Gaussian channel", re.compile(r"\bGaussian channels?\b", re.IGNORECASE))
        for h in hits:
            low_s = h["snippet_300"].lower()
            if "1 mhz" in low_s and "10 mw" in low_s:
                disqualifiers.append(f"Exact 1 MHz / 10 mW calculation found at {h['pages']}.")

    if "berlekamp" in q_low or "massey" in q_low:
        _add_regex_hits(
            "term:Berlekamp-Massey",
            re.compile(r"\b(?:Berlekamp|Berleykamp|Massey)\b", re.IGNORECASE),
        )
        hits.extend(
            _find_proximity_hits(
                chunks,
                re.compile(r"\b(?:Berlekamp|Berleykamp|Massey)\b", re.IGNORECASE),
                re.compile(r"(?:\bcomplexity\b|\border\b|O\s*\()", re.IGNORECASE),
                250,
                "Berlekamp/Massey near complexity/order/O(",
            )
        )
        for h in hits:
            if re.search(r"(?:Berlekamp|Berleykamp|Massey)[^.]{0,140}(?:O\s*\(\s*[^)]+\)|complexity\s+(?:of|is)\s+[^.]+)", h["snippet_300"], re.IGNORECASE):
                disqualifiers.append(f"Complexity bound near Berlekamp/Massey at {h['pages']}.")

    passed = len(disqualifiers) == 0
    verdict = "ok" if passed else "bad"
    if passed:
        reason = f"Searched whole book ({len(hits)} hit(s)); none state the specific asked numeric value/complexity."
    else:
        reason = disqualifiers[0]

    return {
        "id": row["id"],
        "category": "unanswerable",
        "subtype": "near_miss",
        "proposed_verdict": verdict,
        "reason": reason,
        "hits": hits,
        "disqualifiers": disqualifiers,
    }


def _extract_ref_check_items(ref_answer: str) -> tuple[list[str], list[str], list[str]]:
    """Extract `(numbers, capitalized_terms, symbol_free_tech_terms)` from reference answer."""
    # Numbers that are standalone (not glued to letters like GF(2^6) -> handle below cleanly)
    numbers = re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?(?![A-Za-z])", ref_answer)

    # Capitalized terms (ignore sentence-start common stopwords)
    raw_caps = re.findall(r"\b[A-Z][A-Za-z0-9\-]*\b", ref_answer)
    caps: list[str] = []
    for c in raw_caps:
        if c.lower() in _STOP_WORDS:
            continue
        if c not in caps:
            caps.append(c)

    # Symbol-free technical words (alphabetic/hyphenated words len >= 3, not stopwords)
    tech_terms: list[str] = []
    for tok in ref_answer.split():
        cleaned = tok.strip(".,;:!?()[]{}\"'")
        if not cleaned:
            continue
        if any(sym in cleaned for sym in ("=", "^", "/", "*", "+", "<", ">", "(", ")")):
            continue
        if not re.fullmatch(r"[A-Za-z]+(?:-[A-Za-z]+)*", cleaned):
            continue
        low = cleaned.lower()
        if len(low) < 3 or low in _STOP_WORDS:
            continue
        if low not in tech_terms:
            tech_terms.append(low)

    return numbers, caps, tech_terms


def check_book_row(
    row: dict[str, str],
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify verbatim evidence in overlapping chunk, reference terms/numbers, and flags."""
    q = row.get("question", "")
    ref_ans = row.get("reference_answer", "")
    ev = row.get("evidence", "")
    pages_str = row.get("source_pages", "")
    p_start, p_end = parse_source_pages(pages_str)

    norm_ev = _normalize_ws_and_quotes(ev)
    overlapping_matches: list[dict[str, Any]] = []
    other_page_matches: list[dict[str, Any]] = []

    for chunk in chunks:
        c_norm = _normalize_ws_and_quotes(str(chunk.get("text") or ""))
        if not norm_ev or norm_ev not in c_norm:
            continue
        c_start = int(chunk.get("page_start") or chunk.get("page_number") or 0)
        c_end = int(chunk.get("page_end") or c_start)
        overlaps = (p_start == 0) or (c_start <= p_end and p_start <= c_end)
        if overlaps:
            overlapping_matches.append(chunk)
        else:
            other_page_matches.append(chunk)

    verbatim_pass = len(overlapping_matches) > 0
    matched_chunk = overlapping_matches[0] if overlapping_matches else (other_page_matches[0] if other_page_matches else None)
    chunk_text = str(matched_chunk.get("text") or "") if matched_chunk else ""
    combined_ev_and_chunk = _normalize_ws_and_quotes(f"{ev} {chunk_text}")
    combined_lower = combined_ev_and_chunk.lower()

    # Reference check: numbers, capitalized terms, symbol-free technical terms
    numbers, caps, tech_terms = _extract_ref_check_items(ref_ans)
    missing_numbers = [n for n in numbers if n not in combined_ev_and_chunk]
    missing_caps = [
        c for c in caps if not re.search(rf"\b{re.escape(c.lower())}\b", combined_lower)
    ]
    missing_tech = [
        t
        for t in tech_terms
        if not (
            re.search(rf"\b{re.escape(t)}\b", combined_lower)
            or (len(t) >= 5 and t[:5] in combined_lower)
        )
    ]
    # Deduplicate missing items cleanly (e.g. cap term also in tech_terms)
    missing_all: list[str] = []
    for item in missing_numbers + missing_caps + missing_tech:
        if item.lower() not in {x.lower() for x in missing_all}:
            missing_all.append(item)

    terms_pass = len(missing_all) == 0

    # Question & length flags
    flags: list[str] = []
    m_flag = _BOOK_QUESTION_FLAG_RE.search(q)
    if m_flag:
        flags.append(f"Question contains '{m_flag.group(0)}'")
    if _BARE_PRONOUN_START_RE.search(q):
        flags.append("Question starts with a bare pronoun ('it'/'they')")
    word_count = len(ref_ans.split())
    if word_count > 60:
        flags.append(f"Reference answer has {word_count} words (> 60)")
    flags_pass = len(flags) == 0

    all_pass = verbatim_pass and terms_pass and flags_pass
    verdict = "ok" if all_pass else "bad"

    reasons: list[str] = []
    if not verbatim_pass:
        reasons.append(f"Verbatim evidence check failed for source_pages={pages_str}")
    if not terms_pass:
        reasons.append(f"Missing ref terms/numbers in evidence+chunk: {missing_all}")
    if not flags_pass:
        reasons.append("; ".join(flags))
    reason = "All checks passed (verbatim overlap, all ref terms/numbers present, no flags)." if all_pass else " | ".join(reasons)

    return {
        "id": row["id"],
        "category": "book",
        "proposed_verdict": verdict,
        "reason": reason,
        "question": q,
        "reference_answer": ref_ans,
        "evidence": ev,
        "source_pages": pages_str,
        "verbatim_pass": verbatim_pass,
        "matched_pages": _format_pages(matched_chunk) if matched_chunk else "(none)",
        "missing_items": missing_all,
        "flags": flags,
        "ref_word_count": word_count,
    }


def _render_report_markdown(
    results: list[dict[str, Any]],
    decided_rows: list[dict[str, str]],
) -> str:
    """Format the full evidence report as Markdown."""
    counts: dict[str, dict[str, int]] = {
        "unanswerable": {"ok": 0, "bad": 0},
        "book": {"ok": 0, "bad": 0},
    }
    for res in results:
        cat = res["category"]
        counts.setdefault(cat, {"ok": 0, "bad": 0})
        counts[cat][res["proposed_verdict"]] += 1

    lines: list[str] = [
        "# VeriRAG Spot-Check Evidence Report",
        "",
        "## Category Proposed Counts (Undecided Rows)",
        "| Category | Proposed OK | Proposed Bad | Already Decided (Untouched) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cat in ("unanswerable", "book"):
        already = sum(1 for r in decided_rows if (r.get("category") or "").strip() == cat)
        lines.append(
            f"| {cat} | {counts[cat]['ok']} | {counts[cat]['bad']} | {already} |"
        )

    lines.extend(
        [
            "",
            "## Proposed Verdicts",
            "| ID | Category | Proposed Verdict | Reason |",
            "| --- | --- | --- | --- |",
        ]
    )
    for res in results:
        safe_reason = res["reason"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {res['id']} | {res['category']} | {res['proposed_verdict']} | {safe_reason} |"
        )

    if decided_rows:
        lines.extend(["", "## Already Decided Rows (Untouched)"])
        for r in decided_rows:
            lines.append(
                f"- `{r['id']}` ({r.get('category', '')}): `my_verdict={r.get('my_verdict', '')}` — {r.get('my_note', '')}"
            )

    lines.append("")
    for res in results:
        rid = res["id"]
        cat = res["category"]
        lines.append(f"## {rid} ({cat})")
        lines.append(f"- **Proposed Verdict**: `{res['proposed_verdict']}`")
        lines.append(f"- **Reason**: {res['reason']}")

        if cat == "unanswerable":
            subtype = res["subtype"]
            lines.append(f"- **Subtype**: `{subtype}`")
            if subtype == "invented_concept":
                lines.append(f"- **Invented Name**: `{res['invented_name']}`")
                lines.append(f"- **Tokens Searched**: `{', '.join(res['tokens'])}`")
                if res["phrase_variants"]:
                    lines.append(f"- **Phrase Variants**: `{', '.join(res['phrase_variants'])}`")
                lines.append("- **Token Hit Counts**:")
                for tok, cnt in res["token_hits"].items():
                    lines.append(f"  - `{tok}`: {cnt} hit(s)")
                    for s in res["sample_hits"].get(tok, []):
                        lines.append(f"    - sample ({s['pages']}, {s['chapter']}): `{s['snippet_300']}`")
                if res["co_hits"]:
                    lines.append("- **Co-occurrence Hits (<=200 chars)**:")
                    for h in res["co_hits"]:
                        lines.append(f"  - [{h['pair']}] ({h['pages']}, {h['chapter']}): `{h['snippet_300']}`")
                else:
                    lines.append("- **Co-occurrence Hits (<=200 chars)**: None")
            else:
                hits = res.get("hits", [])
                lines.append(f"- **Book Hits ({len(hits)})**:")
                if not hits:
                    lines.append("  - None")
                for idx, h in enumerate(hits, start=1):
                    lbl = h.get("label", "hit")
                    lines.append(
                        f"  - Hit #{idx} [{lbl}] ({h['pages']}, {h['chapter']}): `{h['snippet_300']}`"
                    )
        else:
            lines.append(
                f"- **Verbatim Check**: `{'PASS' if res['verbatim_pass'] else 'FAIL'}` "
                f"(source_pages=`{res['source_pages']}`, matched chunk=`{res['matched_pages']}`)"
            )
            lines.append(
                f"- **Missing Reference Terms/Numbers**: `{res['missing_items'] if res['missing_items'] else 'None'}`"
            )
            lines.append(
                f"- **Question/Length Flags**: `{res['flags'] if res['flags'] else 'None'}` "
                f"(reference words={res['ref_word_count']})"
            )
            q_safe = res["question"].replace("|", "\\|").replace("\n", " ")
            r_safe = res["reference_answer"].replace("|", "\\|").replace("\n", " ")
            e_safe = res["evidence"].replace("|", "\\|").replace("\n", " ")
            lines.extend(
                [
                    "",
                    "| Question | Reference Answer | Evidence |",
                    "| --- | --- | --- |",
                    f"| {q_safe} | {r_safe} | {e_safe} |",
                ]
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def generate_spot_check_report(
    *,
    spot_check_path: Path = DEFAULT_SPOT_CHECK_CSV,
    chunks_path: Path = DEFAULT_CHUNKS_JSONL,
    report_path: Path = DEFAULT_SPOT_CHECK_REPORT,
) -> dict[str, Any]:
    """Gather deterministic evidence for all undecided rows in `spot_check.csv` and write report."""
    rows = _load_spot_rows(spot_check_path)
    chunks = load_chunks(chunks_path)

    decided_rows: list[dict[str, str]] = []
    results: list[dict[str, Any]] = []

    for row in rows:
        if (row.get("my_verdict") or "").strip():
            decided_rows.append(row)
            continue

        cat = (row.get("category") or "").strip()
        if cat == "unanswerable":
            ev = row.get("evidence", "")
            if "[invented_concept]" in ev:
                results.append(check_invented_concept(row, chunks))
            elif "[false_premise]" in ev:
                results.append(check_false_premise(row, chunks))
            else:
                results.append(check_near_miss(row, chunks))
        else:
            results.append(check_book_row(row, chunks))

    report_text = _render_report_markdown(results, decided_rows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")

    counts = {
        "unanswerable": {
            "ok": sum(1 for r in results if r["category"] == "unanswerable" and r["proposed_verdict"] == "ok"),
            "bad": sum(1 for r in results if r["category"] == "unanswerable" and r["proposed_verdict"] == "bad"),
        },
        "book": {
            "ok": sum(1 for r in results if r["category"] == "book" and r["proposed_verdict"] == "ok"),
            "bad": sum(1 for r in results if r["category"] == "book" and r["proposed_verdict"] == "bad"),
        },
    }
    return {
        "report_path": str(report_path),
        "decided_untouched": [r["id"] for r in decided_rows],
        "counts": counts,
        "results": results,
    }


def main() -> int:
    """CLI entry point for `evals/spot_check_report.py`."""
    parser = argparse.ArgumentParser(description="Build deterministic evidence report for evals/spot_check.csv")
    parser.add_argument("--csv", type=Path, default=DEFAULT_SPOT_CHECK_CSV)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_JSONL)
    parser.add_argument("--out", type=Path, default=DEFAULT_SPOT_CHECK_REPORT)
    args = parser.parse_args()

    summary = generate_spot_check_report(
        spot_check_path=args.csv,
        chunks_path=args.chunks,
        report_path=args.out,
    )
    print(f"Report written: {summary['report_path']}")
    print(f"Untouched decided rows: {summary['decided_untouched']}")
    print(f"Proposed counts: {summary['counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
