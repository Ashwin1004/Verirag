"""Draft generator for the 3-category VeriRAG evaluation set (book, web, unanswerable)."""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import numpy as np
from pydantic import BaseModel, Field
from rich.console import Console
from rich.table import Table
from tavily import TavilyClient

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import get_settings  # noqa: E402
from backend.app.llm import complete_structured  # noqa: E402
from backend.app.retrieval.embeddings import embed_documents  # noqa: E402
from evals.dataset import DEFAULT_META_JSON, DEFAULT_REVIEW_CSV, export_review_csv  # noqa: E402

console = Console()

ALLOWED_WEB_DOMAINS: list[str] = [
    "nist.gov",
    "csrc.nist.gov",
    "nvlpubs.nist.gov",
    "ietf.org",
    "rfc-editor.org",
    "iso.org",
    "ieee.org",
    "etsi.org",
    "3gpp.org",
]

_WEB_QUERIES: tuple[str, ...] = (
    "FIPS 203 ML-KEM standard publication date parameter sets NIST",
    "FIPS 204 ML-DSA standard publication date key sizes NIST",
    "FIPS 205 SLH-DSA SPHINCS+ standard NIST",
    "FIPS 202 SHA-3 Keccak output sizes NIST",
    "NIST SP 800-57 symmetric AES RSA key length recommendations",
    "RFC 8439 ChaCha20 Poly1305 key nonce tag size IETF",
    "RFC 9106 Argon2 password hashing variants IETF",
    "RFC 8446 TLS 1.3 cipher suites key exchange IETF",
    "3GPP TS 38.212 5G NR LDPC Polar channel coding",
    "ETSI quantum-safe cryptography QKD standard",
)

_EXTRA_WEB_QUERIES: tuple[str, ...] = (
    "RFC 7748 Curve25519 Curve448 key size bits IETF",
    "RFC 8032 Ed25519 Ed448 signature size bytes IETF",
    "RFC 7693 BLAKE2b BLAKE2s digest size IETF",
    "NIST SP 800-185 cSHAKE KMAC TupleHash ParallelHash",
)


class _BookDraftItem(BaseModel):
    chunk_id: str
    question_type: Literal[
        "definition",
        "factual_lookup",
        "numeric_detail",
        "procedure",
        "why_how",
        "comparison",
    ]
    question: str
    reference_answer: str
    evidence: str


class _BookDraftBatch(BaseModel):
    items: list[_BookDraftItem] = Field(default_factory=list)


class _GKFlagItem(BaseModel):
    id: str
    general_knowledge_risk: Literal["yes", "no"]
    reason: str


class _GKFlagBatch(BaseModel):
    items: list[_GKFlagItem] = Field(default_factory=list)


class _WebDraftItem(BaseModel):
    question: str
    reference_answer: str
    source_url: str
    evidence: str


class _WebDraftBatch(BaseModel):
    items: list[_WebDraftItem] = Field(default_factory=list)


class _UnanswerableItem(BaseModel):
    subtype: Literal["invented_concept", "false_premise", "unknowable"]
    question: str
    reason: str


class _UnanswerableBatch(BaseModel):
    items: list[_UnanswerableItem] = Field(default_factory=list)


class _NearMissItem(BaseModel):
    chunk_id: str
    question: str
    book_covers: str
    missing_detail: str
    missing_probe: str


class _NearMissBatch(BaseModel):
    items: list[_NearMissItem] = Field(default_factory=list)


def load_chunks(chunks_path: Path) -> list[dict[str, Any]]:
    """Load chunk records from `chunks.jsonl`."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"chunks.jsonl not found at {chunks_path}")
    return [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _chapter_sort_key(chapter: str) -> tuple[int, str]:
    """Sort chapters naturally (1, 2, ..., 10)."""
    m = re.match(r"^(\d+)\b", chapter.strip())
    if m:
        return (int(m.group(1)), chapter)
    return (0, chapter)


def _stratified_sample_chunks(
    chunks: list[dict[str, Any]],
    target_questions: int = 92,
) -> list[tuple[dict[str, Any], int]]:
    """Select eligible non-Pre-requisite chunks proportionally across Chapters 1-10."""
    eligible = [
        c
        for c in chunks
        if not c.get("math_heavy", False)
        and not c.get("low_quality", False)
        and str(c.get("chapter") or "").strip() != "Pre-requisite"
    ]
    by_chapter: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in eligible:
        by_chapter[str(c.get("chapter") or "Unknown")].append(c)

    for ch in by_chapter:
        by_chapter[ch].sort(
            key=lambda c: (int(c.get("page_start") or 0), int(c.get("chunk_index") or 0))
        )

    total_elig = sum(len(v) for v in by_chapter.values())
    chapter_targets: dict[str, int] = {}
    for ch in sorted(by_chapter, key=_chapter_sort_key):
        ch_chunks = by_chapter[ch]
        prop = max(4, round(target_questions * (len(ch_chunks) / total_elig)))
        chapter_targets[ch] = prop

    selected: list[tuple[dict[str, Any], int]] = []
    for ch in sorted(by_chapter, key=_chapter_sort_key):
        ch_chunks = by_chapter[ch]
        q_target = chapter_targets[ch]
        num_chunks = min(len(ch_chunks), max(1, math.ceil(q_target / 2)))
        if num_chunks == len(ch_chunks):
            chosen = ch_chunks
        else:
            step = len(ch_chunks) / num_chunks
            chosen = [ch_chunks[min(len(ch_chunks) - 1, int(i * step))] for i in range(num_chunks)]

        base_q = q_target // len(chosen)
        rem = q_target % len(chosen)
        for idx, chunk in enumerate(chosen):
            q_cnt = base_q + (1 if idx < rem else 0)
            if q_cnt > 0:
                selected.append((chunk, q_cnt))

    return selected


def _normalize_ws(text: str) -> str:
    """Collapse internal whitespace for resilient substring comparisons."""
    return " ".join(text.split())


def _evidence_matches_chunk(evidence: str, chunk_text: str) -> bool:
    """Return True if `evidence` appears verbatim (exact or whitespace-normalized) in `chunk_text`."""
    ev = evidence.strip()
    if len(ev) < 15:
        return False
    if ev in chunk_text:
        return True
    return _normalize_ws(ev) in _normalize_ws(chunk_text)


def generate_book_drafts(chunks: list[dict[str, Any]], target_questions: int = 92) -> list[dict[str, Any]]:
    """Generate stratified `'book'` evaluation drafts across Chapters 1-10."""
    selected = _stratified_sample_chunks(chunks, target_questions=target_questions)
    by_chapter: dict[str, list[tuple[dict[str, Any], int]]] = defaultdict(list)
    for chunk, q_cnt in selected:
        by_chapter[str(chunk.get("chapter") or "Unknown")].append((chunk, q_cnt))

    drafts: list[dict[str, Any]] = []
    q_idx = 1

    for chapter in sorted(by_chapter, key=_chapter_sort_key):
        pairs = by_chapter[chapter]
        for i in range(0, len(pairs), 2):
            batch = pairs[i : i + 2]
            batch_q_total = sum(cnt for _, cnt in batch)
            chunk_map = {c["chunk_id"]: c for c, _ in batch}

            excerpt_blocks = []
            for c, cnt in batch:
                p_start = int(c.get("page_start") or c.get("page_number") or 0)
                p_end = int(c.get("page_end") or p_start)
                excerpt_blocks.append(
                    f"CHUNK_ID: {c['chunk_id']} | CHAPTER: {chapter} | PAGES: {p_start}-{p_end} "
                    f"| TARGET_QUESTIONS: {cnt}\n{c['text']}"
                )

            prompt = (
                f"Generate exactly {batch_q_total} self-contained exam/evaluation questions from the "
                f"textbook excerpts below (all from chapter '{chapter}').\n"
                "Rules:\n"
                "1. Distribute questions across the excerpts according to TARGET_QUESTIONS.\n"
                "2. Vary question_type across: definition, factual_lookup, numeric_detail, procedure, "
                "why_how, and comparison (comparing two concepts within the chapter when applicable).\n"
                "3. Questions MUST be completely self-contained (never say 'according to the text above' "
                "or 'in this excerpt') and MUST NOT require reading garbled symbols/equations.\n"
                "4. `evidence` MUST be a complete sentence copied VERBATIM from the cited CHUNK_ID.\n"
                "5. `reference_answer` must be concise, accurate, and directly supported by the evidence.\n\n"
                + "\n\n---\n\n".join(excerpt_blocks)
            )
            res = complete_structured(
                [
                    {"role": "system", "content": "You create strict, verifiable RAG benchmark datasets."},
                    {"role": "user", "content": prompt},
                ],
                _BookDraftBatch,
                role="judge",
                temperature=0.0,
                max_completion_tokens=1600,
            )

            for item in res.parsed.items:
                chunk = chunk_map.get(item.chunk_id)
                if chunk is None:
                    chunk = next(
                        (c for c, _ in batch if _evidence_matches_chunk(item.evidence, c["text"])),
                        None,
                    )
                if chunk is None or not _evidence_matches_chunk(item.evidence, chunk["text"]):
                    continue

                p_start = int(chunk.get("page_start") or chunk.get("page_number") or 0)
                p_end = int(chunk.get("page_end") or p_start)
                src_pages = f"{p_start}" if p_start == p_end else f"{p_start}-{p_end}"

                drafts.append(
                    {
                        "id": f"book_{q_idx:03d}",
                        "category": "book",
                        "question": item.question.strip(),
                        "reference_answer": item.reference_answer.strip(),
                        "evidence": item.evidence.strip(),
                        "source_pages": src_pages,
                        "page_start": p_start,
                        "page_end": p_end,
                        "source_url": "",
                        "general_knowledge_risk": "no",
                        "general_knowledge_reason": "",
                        "chapter": chapter,
                        "chunk_id": chunk["chunk_id"],
                        "question_type": item.question_type,
                        "retrieval_date": "",
                    }
                )
                q_idx += 1

    return drafts


def flag_general_knowledge_risk(book_drafts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flag book questions likely answerable by a strong LLM without the textbook, sorting them last."""
    if not book_drafts:
        return book_drafts

    by_id = {d["id"]: d for d in book_drafts}
    batch_size = 20
    for start in range(0, len(book_drafts), batch_size):
        batch = book_drafts[start : start + batch_size]
        if start > 0:
            # Stay comfortably under 1,000 OTPM on qwen/qwen3.8-27b.
            time.sleep(35)
        q_lines = "\n".join(f"- {d['id']}: {d['question']}" for d in batch)
        prompt = (
            "For each textbook evaluation question below, judge whether a strong general-purpose LLM "
            "could likely answer it accurately WITHOUT reading the specific textbook:\n"
            "- 'yes' (flagged risk): famous historical trivia (e.g., who founded information theory), "
            "textbook-standard universal definitions (e.g., what is Shannon entropy / symmetric cryptography), "
            "or well-known universal formulas/facts.\n"
            "- 'no' (book-grounded): specific worked example numbers, specific textbook parameters/tables, "
            "specific theorem derivations/assumptions, or detailed multi-part comparisons tied to the text.\n\n"
            f"Questions:\n{q_lines}"
        )
        res = complete_structured(
            [
                {"role": "system", "content": "You audit benchmark questions for parametric knowledge leakage."},
                {"role": "user", "content": prompt},
            ],
            _GKFlagBatch,
            role="judge",
            temperature=0.0,
            max_completion_tokens=700,
        )
        for item in res.parsed.items:
            target = by_id.get(item.id)
            if target is not None:
                target["general_knowledge_risk"] = item.general_knowledge_risk
                target["general_knowledge_reason"] = item.reason.strip()

    # Keep unflagged ("no") first and flagged ("yes") last so reviewer can easily prune them.
    book_drafts.sort(key=lambda d: (1 if d.get("general_knowledge_risk") == "yes" else 0, d["id"]))
    return book_drafts


def _is_allowed_domain(url: str) -> bool:
    """Return True if `url` belongs to one of `ALLOWED_WEB_DOMAINS`."""
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return False
    return any(host == dom or host.endswith("." + dom) for dom in ALLOWED_WEB_DOMAINS)


def _extract_key_terms(question: str, answer: str) -> list[str]:
    """Extract distinctive technical terms/acronyms to check book overlap."""
    combined = f"{question} {answer}"
    acronyms = re.findall(r"\b[A-Z][A-Z0-9\-]{2,}\b", combined)
    proper = re.findall(r"\b[A-Z][a-z]{3,}\b", combined)
    stop = {"What", "When", "Which", "Where", "Does", "How", "NIST", "FIPS", "IEEE", "IETF", "ETSI", "3GPP", "RFC"}
    terms = [t for t in acronyms + proper if t not in stop]
    seen: set[str] = set()
    unique: list[str] = []
    for t in terms:
        low = t.lower()
        if low not in seen:
            seen.add(low)
            unique.append(t)
    return unique[:6]


def _check_book_overlap(question: str, answer: str, book_texts_lower: list[str]) -> bool:
    """Return True if core technical terms from a web candidate appear in `chunks.jsonl`."""
    terms = _extract_key_terms(question, answer)
    if not terms:
        return False
    # Check distinctive proper nouns / standards (e.g., Kyber, ML-KEM, Dilithium, Argon2, Keccak, Polar)
    hits = 0
    for term in terms[:4]:
        low = term.lower()
        if any(low in txt for txt in book_texts_lower):
            hits += 1
    return hits >= 2 or (len(terms) == 1 and hits == 1)


def generate_web_drafts(chunks: list[dict[str, Any]], target_questions: int = 20) -> list[dict[str, Any]]:
    """Use Tavily restricted to authoritative domains + JUDGE_MODEL to draft `'web'` questions."""
    settings = get_settings()
    if not settings.TAVILY_API_KEY.strip():
        raise RuntimeError("TAVILY_API_KEY is missing in .env")

    tavily = TavilyClient(api_key=settings.TAVILY_API_KEY)
    today = datetime.date.today().isoformat()
    book_texts_lower = [str(c.get("text", "")).lower() for c in chunks]

    snippets_blocks: list[str] = []
    seen_urls: set[str] = set()
    for query in _WEB_QUERIES:
        resp = tavily.search(
            query=query,
            search_depth="advanced",
            max_results=3,
            include_domains=ALLOWED_WEB_DOMAINS,
        )
        for r in resp.get("results", []):
            url = str(r.get("url") or "").strip()
            if not url or not _is_allowed_domain(url) or url in seen_urls:
                continue
            seen_urls.add(url)
            title = str(r.get("title") or "").strip()
            content = " ".join(str(r.get("content") or "").split())[:700]
            if content:
                snippets_blocks.append(f"URL: {url}\nTITLE: {title}\nSNIPPET: {content}")

    if not snippets_blocks:
        raise RuntimeError("Tavily returned no authoritative domain results.")

    drafts: list[dict[str, Any]] = []
    q_idx = 1
    # Process in 4 small batches (max_completion_tokens=750) to stay under 1,000 OTPM.
    num_batches = 4
    batch_size = max(1, math.ceil(len(snippets_blocks) / num_batches))
    dropped_overlap = 0

    for b_idx, start in enumerate(range(0, len(snippets_blocks), batch_size)):
        if b_idx > 0:
            time.sleep(35)
        sub = snippets_blocks[start : start + batch_size]
        prompt = (
            "Using ONLY the authoritative standards snippets below, write 7 self-contained factual "
            "questions on modern cryptography or channel coding standards NOT found in classical textbooks.\n"
            "STRICT RULES:\n"
            "1. Every question must be completely self-contained (never say 'according to the text/comparison').\n"
            "2. Each `reference_answer` must be ONE short, stable factual value (standard number, final "
            "publication date, parameter/key/digest size, or standardized algorithm name).\n"
            "3. `source_url` MUST be copied verbatim from the snippet URL.\n"
            "4. `evidence` MUST be a short verbatim supporting sentence from the snippet.\n\n"
            + "\n\n---\n\n".join(sub)
        )
        res = complete_structured(
            [
                {"role": "system", "content": "You author authoritative standards benchmark Q&A pairs."},
                {"role": "user", "content": prompt},
            ],
            _WebDraftBatch,
            role="judge",
            temperature=0.0,
            max_completion_tokens=750,
        )
        for item in res.parsed.items:
            url = item.source_url.strip()
            if not _is_allowed_domain(url):
                continue
            if _check_book_overlap(item.question, item.reference_answer, book_texts_lower):
                dropped_overlap += 1
                continue
            drafts.append(
                {
                    "id": f"web_{q_idx:03d}",
                    "category": "web",
                    "question": item.question.strip(),
                    "reference_answer": item.reference_answer.strip(),
                    "evidence": item.evidence.strip(),
                    "source_pages": "",
                    "page_start": 0,
                    "page_end": 0,
                    "source_url": url,
                    "general_knowledge_risk": "",
                    "general_knowledge_reason": "",
                    "chapter": "",
                    "chunk_id": "",
                    "question_type": "web",
                    "retrieval_date": today,
                }
            )
            q_idx += 1

    if len(drafts) < target_questions:
        extra_blocks: list[str] = []
        for query in _EXTRA_WEB_QUERIES:
            resp = tavily.search(
                query=query,
                search_depth="advanced",
                max_results=2,
                include_domains=ALLOWED_WEB_DOMAINS,
            )
            for r in resp.get("results", []):
                url = str(r.get("url") or "").strip()
                if not url or not _is_allowed_domain(url) or url in seen_urls:
                    continue
                seen_urls.add(url)
                title = str(r.get("title") or "").strip()
                content = " ".join(str(r.get("content") or "").split())[:700]
                if content:
                    extra_blocks.append(f"URL: {url}\nTITLE: {title}\nSNIPPET: {content}")
        if extra_blocks:
            need = max(6, target_questions - len(drafts) + 2)
            prompt = (
                f"Using ONLY the authoritative standards snippets below, write {need} self-contained factual "
                "questions on modern cryptographic RFCs/NIST standards NOT found in classical textbooks.\n"
                "STRICT RULES:\n"
                "1. Every question must be completely self-contained.\n"
                "2. Each `reference_answer` must be ONE short, stable factual value.\n"
                "3. `source_url` MUST be copied verbatim from the snippet URL.\n"
                "4. `evidence` MUST be a short verbatim supporting sentence from the snippet.\n\n"
                + "\n\n---\n\n".join(extra_blocks)
            )
            res = complete_structured(
                [
                    {"role": "system", "content": "You author authoritative standards benchmark Q&A pairs."},
                    {"role": "user", "content": prompt},
                ],
                _WebDraftBatch,
                role="judge",
                temperature=0.0,
                max_completion_tokens=750,
            )
            for item in res.parsed.items:
                url = item.source_url.strip()
                if not _is_allowed_domain(url):
                    continue
                if _check_book_overlap(item.question, item.reference_answer, book_texts_lower):
                    dropped_overlap += 1
                    continue
                drafts.append(
                    {
                        "id": f"web_{q_idx:03d}",
                        "category": "web",
                        "question": item.question.strip(),
                        "reference_answer": item.reference_answer.strip(),
                        "evidence": item.evidence.strip(),
                        "source_pages": "",
                        "page_start": 0,
                        "page_end": 0,
                        "source_url": url,
                        "general_knowledge_risk": "",
                        "general_knowledge_reason": "",
                        "chapter": "",
                        "chunk_id": "",
                        "question_type": "web",
                        "retrieval_date": today,
                    }
                )
                q_idx += 1

    console.print(
        f"[cyan]Web drafts:[/cyan] {len(drafts)} authoritative candidates kept "
        f"(dropped {dropped_overlap} overlapping book terms)"
    )
    return drafts[:target_questions]


def generate_unanswerable_drafts(
    chunks: list[dict[str, Any]],
    chapters: list[str],
    near_miss_count: int = 8,
) -> list[dict[str, Any]]:
    """Keep invented/false-premise drafts and add `near_miss` candidates grounded in real chunks."""
    chapter_list = ", ".join(chapters)
    all_items: list[_UnanswerableItem] = []

    # Reuse the cached invented + false-premise batch prompts and filter to invented/false_premise.
    for b_idx in range(2):
        if b_idx > 0:
            time.sleep(35)
        focus = (
            "Focus on invented_concept and false_premise questions."
            if b_idx == 0
            else "Focus on unknowable and additional distinct false_premise/invented_concept questions."
        )
        prompt = (
            f"Generate 10 unanswerable questions for an assistant backed by a textbook "
            f"on Information Theory, Coding and Cryptography with chapters: {chapter_list}.\n"
            f"{focus}\n"
            "Include ONLY these three subtypes:\n"
            "1. invented_concept: asks about a plausible-sounding but completely fictional theorem, code, "
            "cipher, or bound (e.g., 'Bose-Shannon Hyperbolic Parity Bound' or 'Zeta-17 Lattice Cipher').\n"
            "2. false_premise: asks a leading question built on a mathematically or factually false claim "
            "about the book (e.g., 'Why does the book prove that Shannon entropy is always negative?').\n"
            "3. unknowable: asks about unknowable facts (e.g., future private keys, unpublished secret keys, "
            "what the author will include in an unwritten 5th edition).\n"
            "CRITICAL: Do NOT include general off-topic trivia (like capitals, weather, or celebrities).\n"
            "For each item, provide a concise one-line `reason` explaining why it is unanswerable."
        )
        res = complete_structured(
            [
                {"role": "system", "content": "You design adversarial unanswerable test questions for RAG."},
                {"role": "user", "content": prompt},
            ],
            _UnanswerableBatch,
            role="judge",
            temperature=0.0,
            max_completion_tokens=700,
        )
        for item in res.parsed.items:
            if item.subtype in ("invented_concept", "false_premise"):
                all_items.append(item)

    drafts: list[dict[str, Any]] = []
    q_idx = 1
    for item in all_items:
        drafts.append(
            {
                "id": f"unans_{q_idx:03d}",
                "category": "unanswerable",
                "question": item.question.strip(),
                "reference_answer": "REFUSE",
                "evidence": f"[{item.subtype}] {item.reason.strip()}",
                "source_pages": "",
                "page_start": 0,
                "page_end": 0,
                "source_url": "",
                "general_knowledge_risk": "",
                "general_knowledge_reason": "",
                "chapter": "",
                "chunk_id": "",
                "question_type": item.subtype,
                "retrieval_date": "",
            }
        )
        q_idx += 1

    # Generate 8 near-miss candidates grounded in real non-Pre-requisite chunks across 8 chapters.
    eligible = [
        c
        for c in chunks
        if not c.get("math_heavy")
        and not c.get("low_quality")
        and str(c.get("chapter") or "") != "Pre-requisite"
    ]
    by_ch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in eligible:
        by_ch[str(c.get("chapter") or "")].append(c)

    chosen_chunks: list[dict[str, Any]] = []
    for ch in sorted(by_ch, key=_chapter_sort_key):
        ch_list = by_ch[ch]
        chosen_chunks.append(ch_list[len(ch_list) // 3])
        if len(chosen_chunks) >= near_miss_count:
            break

    book_full_text_lower = "\n".join(str(c.get("text", "")).lower() for c in chunks)
    for start in range(0, len(chosen_chunks), 4):
        time.sleep(35)
        batch = chosen_chunks[start : start + 4]
        chunk_map = {c["chunk_id"]: c for c in batch}
        blocks = [
            f"CHUNK_ID: {c['chunk_id']} | CHAPTER: {c['chapter']} | PAGES: {c['page_start']}-{c['page_end']}\n{c['text']}"
            for c in batch
        ]
        prompt = (
            f"For each of the {len(batch)} textbook excerpts below, write ONE 'near-miss' unanswerable "
            "question about a REAL topic that the excerpt covers, asking for a specific detail that the "
            "textbook does NOT provide (e.g., a specific benchmark/throughput number, a specific named "
            "table value, a specific real-world deployment/experiment metric, or a specific named example).\n"
            "Rules:\n"
            "1. The topic itself IS in the textbook, so naive retrieval will find relevant-looking chunks.\n"
            "2. The specific requested detail MUST be absent from the textbook.\n"
            "3. `book_covers`: brief note of what the book DOES cover on that topic (with page numbers).\n"
            "4. `missing_detail`: brief note of what specific detail is absent.\n"
            "5. `missing_probe`: a short 1-3 word unique phrase/value from the missing detail for Ctrl+F verification.\n\n"
            + "\n\n---\n\n".join(blocks)
        )
        res = complete_structured(
            [
                {"role": "system", "content": "You create high-precision near-miss unanswerable test cases."},
                {"role": "user", "content": prompt},
            ],
            _NearMissBatch,
            role="judge",
            temperature=0.0,
            max_completion_tokens=750,
        )
        for item in res.parsed.items:
            c = chunk_map.get(item.chunk_id)
            p_start = int(c.get("page_start") or 0) if c else 0
            p_end = int(c.get("page_end") or p_start) if c else 0
            probe = item.missing_probe.strip().lower()
            probe_found = bool(probe and len(probe) >= 3 and probe in book_full_text_lower)
            flag_note = " [VERIFY_PROBE_FOUND_IN_BOOK]" if probe_found else ""
            drafts.append(
                {
                    "id": f"unans_{q_idx:03d}",
                    "category": "unanswerable",
                    "question": item.question.strip(),
                    "reference_answer": "REFUSE",
                    "evidence": (
                        f"[near_miss]{flag_note} Book covers: {item.book_covers.strip()} | "
                        f"Missing detail (Ctrl+F '{item.missing_probe.strip()}'): {item.missing_detail.strip()}"
                    ),
                    "source_pages": f"{p_start}-{p_end}" if p_start else "",
                    "page_start": p_start,
                    "page_end": p_end,
                    "source_url": "",
                    "general_knowledge_risk": "",
                    "general_knowledge_reason": "",
                    "chapter": str(c.get("chapter") or "") if c else "",
                    "chunk_id": item.chunk_id,
                    "question_type": "near_miss",
                    "retrieval_date": "",
                }
            )
            q_idx += 1

    return drafts


def deduplicate_drafts(
    drafts: list[dict[str, Any]], threshold: float = 0.88
) -> tuple[list[dict[str, Any]], int]:
    """Remove near-duplicate draft questions using embedding cosine similarity."""
    if len(drafts) <= 1:
        return drafts, 0
    vecs = np.asarray(embed_documents([d["question"] for d in drafts]), dtype=np.float32)
    sim_matrix = vecs @ vecs.T

    kept: list[dict[str, Any]] = []
    kept_indices: list[int] = []
    removed = 0
    for idx, draft in enumerate(drafts):
        is_dup = any(float(sim_matrix[idx, j]) >= threshold for j in kept_indices)
        if is_dup:
            removed += 1
            continue
        kept.append(draft)
        kept_indices.append(idx)
    return kept, removed


def run_pre_review_checks(
    drafts: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify book evidence verbatim presence, chapter coverage, and GK risk counts."""
    chunk_by_id = {c["chunk_id"]: c for c in chunks}
    all_chapters = sorted(
        {
            str(c.get("chapter") or "Unknown")
            for c in chunks
            if str(c.get("chapter") or "").strip() != "Pre-requisite"
        },
        key=_chapter_sort_key,
    )

    verified_book = 0
    failed_book: list[str] = []
    chapter_counts: Counter[str] = Counter()
    gk_flagged = 0

    for d in drafts:
        if d["category"] == "book":
            c = chunk_by_id.get(d.get("chunk_id", ""))
            ok_text = c is not None and _evidence_matches_chunk(d["evidence"], c["text"])
            p_start = int(c.get("page_start") or 0) if c else -1
            p_end = int(c.get("page_end") or 0) if c else -1
            expected_pages = f"{p_start}" if p_start == p_end else f"{p_start}-{p_end}"
            ok_pages = d["source_pages"] == expected_pages
            if ok_text and ok_pages:
                verified_book += 1
            else:
                failed_book.append(d["id"])
            chapter_counts[d["chapter"]] += 1
            if d.get("general_knowledge_risk") == "yes":
                gk_flagged += 1

    missing_chapters = [ch for ch in all_chapters if chapter_counts.get(ch, 0) == 0]
    return {
        "verified_book": verified_book,
        "failed_book": failed_book,
        "gk_flagged_book": gk_flagged,
        "chapter_counts": {ch: chapter_counts.get(ch, 0) for ch in all_chapters},
        "missing_chapters": missing_chapters,
        "category_counts": dict(Counter(d["category"] for d in drafts)),
    }


def _load_existing_book_drafts(
    chunks: list[dict[str, Any]],
    review_csv_path: Path,
    meta_json_path: Path,
    min_target: int = 83,
) -> list[dict[str, Any]]:
    """Reuse existing verified non-Pre-requisite 'book' drafts and top up if needed."""
    import csv

    if not review_csv_path.exists() or not meta_json_path.exists():
        return generate_book_drafts(chunks, target_questions=92)

    meta_map = json.loads(meta_json_path.read_text(encoding="utf-8"))
    reused: list[dict[str, Any]] = []
    used_chunk_ids: set[str] = set()
    with review_csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if (row.get("category") or "").strip() != "book":
                continue
            extra = meta_map.get(row["id"], {})
            ch = str(extra.get("chapter") or "").strip()
            if ch == "Pre-requisite":
                continue
            cid = str(extra.get("chunk_id") or "")
            if cid:
                used_chunk_ids.add(cid)
            reused.append(
                {
                    "id": row["id"],
                    "category": "book",
                    "question": row["question"].strip(),
                    "reference_answer": row["reference_answer"].strip(),
                    "evidence": row["evidence"].strip(),
                    "source_pages": row["source_pages"].strip(),
                    "page_start": int(extra.get("page_start") or 0),
                    "page_end": int(extra.get("page_end") or 0),
                    "source_url": "",
                    "general_knowledge_risk": row.get("general_knowledge_risk", "no") or "no",
                    "general_knowledge_reason": extra.get("general_knowledge_reason", ""),
                    "chapter": ch,
                    "chunk_id": cid,
                    "question_type": extra.get("question_type", ""),
                    "retrieval_date": "",
                }
            )

    if len(reused) < min_target:
        # Sample 2 fresh unused eligible chunks from smaller chapters to replace dropped rows.
        fresh_pool = [
            c
            for c in chunks
            if not c.get("math_heavy")
            and not c.get("low_quality")
            and str(c.get("chapter") or "") != "Pre-requisite"
            and c["chunk_id"] not in used_chunk_ids
        ]
        if len(fresh_pool) >= 2:
            pick = [fresh_pool[len(fresh_pool) // 3], fresh_pool[(2 * len(fresh_pool)) // 3]]
            blocks = [
                f"CHUNK_ID: {c['chunk_id']} | CHAPTER: {c['chapter']} | PAGES: {c['page_start']}-{c['page_end']}\n{c['text']}"
                for c in pick
            ]
            res = complete_structured(
                [
                    {"role": "system", "content": "You create strict, verifiable RAG benchmark datasets."},
                    {
                        "role": "user",
                        "content": (
                            "Generate 4 self-contained exam questions (2 per chunk) with verbatim `evidence` "
                            "copied from the cited CHUNK_ID:\n\n" + "\n\n---\n\n".join(blocks)
                        ),
                    },
                ],
                _BookDraftBatch,
                role="judge",
                temperature=0.0,
                max_completion_tokens=750,
            )
            chunk_map = {c["chunk_id"]: c for c in pick}
            for item in res.parsed.items:
                c = chunk_map.get(item.chunk_id)
                if c and _evidence_matches_chunk(item.evidence, c["text"]):
                    p_start = int(c.get("page_start") or 0)
                    p_end = int(c.get("page_end") or p_start)
                    reused.append(
                        {
                            "id": f"book_rep_{len(reused)+1}",
                            "category": "book",
                            "question": item.question.strip(),
                            "reference_answer": item.reference_answer.strip(),
                            "evidence": item.evidence.strip(),
                            "source_pages": f"{p_start}" if p_start == p_end else f"{p_start}-{p_end}",
                            "page_start": p_start,
                            "page_end": p_end,
                            "source_url": "",
                            "general_knowledge_risk": "no",
                            "general_knowledge_reason": "",
                            "chapter": str(c.get("chapter") or ""),
                            "chunk_id": c["chunk_id"],
                            "question_type": item.question_type,
                            "retrieval_date": "",
                        }
                    )

    for idx, d in enumerate(reused, start=1):
        d["id"] = f"book_{idx:03d}"
    return reused


def main() -> int:
    """Generate draft evaluation questions, run automated checks, and export `evals/review.csv`."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("backend").setLevel(logging.INFO)

    parser = argparse.ArgumentParser(description="Generate draft VeriRAG evaluation dataset")
    parser.add_argument("--book-target", type=int, default=92)
    parser.add_argument("--web-target", type=int, default=20)
    parser.add_argument("--near-miss-target", type=int, default=8)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_REVIEW_CSV)
    parser.add_argument("--out-meta", type=Path, default=DEFAULT_META_JSON)
    parser.add_argument(
        "--reuse-book",
        action="store_true",
        help="Reuse existing non-Pre-requisite book drafts from review.csv and top up replacements.",
    )
    args = parser.parse_args()

    settings = get_settings()
    chunks = load_chunks(settings.PROCESSED_DIR / "chunks.jsonl")
    chapters = sorted(
        {
            str(c.get("chapter") or "Unknown")
            for c in chunks
            if str(c.get("chapter") or "").strip() != "Pre-requisite"
        },
        key=_chapter_sort_key,
    )

    console.print("[cyan]Generating 'book' drafts (Chapters 1-10)...[/cyan]")
    if args.reuse_book:
        book_drafts = _load_existing_book_drafts(chunks, args.out_csv, args.out_meta)
    else:
        book_drafts = generate_book_drafts(chunks, target_questions=args.book_target)

    console.print("[cyan]Flagging 'book' general_knowledge_risk...[/cyan]")
    book_drafts = flag_general_knowledge_risk(book_drafts)

    console.print("[cyan]Generating 'web' drafts (authoritative domains)...[/cyan]")
    web_drafts = generate_web_drafts(chunks, target_questions=args.web_target)

    console.print("[cyan]Generating 'unanswerable' drafts (invented, false-premise, near-miss)...[/cyan]")
    unans_drafts = generate_unanswerable_drafts(
        chunks, chapters, near_miss_count=args.near_miss_target
    )

    combined = book_drafts + web_drafts + unans_drafts
    deduped, removed_dups = deduplicate_drafts(combined, threshold=settings.EVAL_DEDUP_THRESHOLD)
    # Re-sort book rows so general_knowledge_risk="yes" stay last after dedup.
    book_final = [d for d in deduped if d["category"] == "book"]
    book_final.sort(key=lambda d: (1 if d.get("general_knowledge_risk") == "yes" else 0, d["id"]))
    other_final = [d for d in deduped if d["category"] != "book"]
    final_drafts = book_final + other_final

    checks = run_pre_review_checks(final_drafts, chunks)
    export_review_csv(final_drafts, review_csv_path=args.out_csv, meta_json_path=args.out_meta)

    console.print(
        f"\n[green]Exported {len(final_drafts)} drafts[/green] to {args.out_csv} "
        f"(removed {removed_dups} near-duplicate(s), category counts={checks['category_counts']})"
    )
    console.print(
        f"Book evidence verbatim verified: {checks['verified_book']} "
        f"(failed={len(checks['failed_book'])}) | Book GK-risk flagged: {checks['gk_flagged_book']}"
    )

    ch_table = Table(title="Draft 'book' Questions per Chapter")
    ch_table.add_column("Chapter", style="bold")
    ch_table.add_column("Count", justify="right")
    for ch, cnt in checks["chapter_counts"].items():
        ch_table.add_row(ch, str(cnt))
    console.print(ch_table)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
