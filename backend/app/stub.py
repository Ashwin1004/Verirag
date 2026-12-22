"""Deterministic `LLM_STUB=1` mode for zero-quota API load tests and offline verification."""

from __future__ import annotations

import json
import os
import random
import re
import time
from typing import Any, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

_GREETING_RE = re.compile(
    r"^\s*(?:"
    r"(?:hi+|hii+|hello+|hey+|hola|howdy|yo|sup|greetings)"
    r"(?:[\s,!.\-?]+(?:there|everyone|all|verirag|bot|assistant|"
    r"how\s+(?:are|r)\s+(?:you|u)(?:\s+doing)?|what'?s\s+up|good\s+(?:morning|afternoon|evening)))*"
    r"|(?:good\s+(?:morning|afternoon|evening|night))"
    r"|(?:how\s+(?:are|r)\s+(?:you|u)(?:\s+doing)?)"
    r"|(?:who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|help)"
    r"|(?:thanks?(?:\s+(?:you|a\s+lot|so\s+much))?|thank\s+you(?:\s+(?:very\s+much|so\s+much))?|bye|goodbye)"
    r")[!?.\s]*$",
    re.IGNORECASE,
)


def is_casual_greeting(text: str) -> bool:
    """Return True for conversational greetings, pleasantries, or identity small talk."""
    return bool(_GREETING_RE.match((text or "").strip()))

_SOURCE_BLOCK_RE = re.compile(
    r'<untrusted_source\s+id="(\d+)"[^>]*>\s*(.*?)\s*</untrusted_source>',
    re.DOTALL,
)
_NUMBERED_BLOCK_RE = re.compile(r"(?:^|\n)\[(\d+)\]\s+[^\n]+\n(.*?)(?=\n\[(\d+)\]\s|\Z)", re.DOTALL)
_GARBLED_MATH_RE = re.compile(r"[\u00a0-\u02ff]|(?:\b[a-zA-Z]\s+){4,}")
_QUIZ_HEADER_RE = re.compile(r"(?:YOU ARE NOW READY TO ATTEMPT|LINKED TO LO|Solved problems|Review questions)", re.IGNORECASE)


def is_stub_mode(settings: Any | None = None) -> bool:
    """Return True if `LLM_STUB=1` env var or `settings.LLM_STUB` is set."""
    if os.getenv("LLM_STUB", "").strip() == "1":
        return True
    if settings is not None and bool(getattr(settings, "LLM_STUB", False)):
        return True
    return False


def _maybe_stub_sleep() -> float:
    """Optional simulated latency in seconds controlled by `LLM_STUB_DELAY_MS` (default 0)."""
    raw = os.getenv("LLM_STUB_DELAY_MS", "0").strip()
    try:
        ms = float(raw)
    except ValueError:
        ms = 0.0
    if ms <= 0:
        return 0.0
    jitter = ms * random.uniform(0.6, 1.4)
    time.sleep(jitter / 1000.0)
    return round(jitter / 1000.0, 4)


def _extract_question_from_messages(messages: list[dict[str, str]]) -> str:
    """Extract only the clean user question line from prompt message wrapper."""
    raw = str(messages[-1].get("content", "") if messages else "").strip()
    m = re.search(
        r"Question:\s*(.+?)(?=\n(?:False premise|Sources:|Passages:)|$|\n)",
        raw,
        re.DOTALL,
    )
    if m:
        return " ".join(m.group(1).split())
    return " ".join(raw.splitlines()[0].split()) if raw else ""


def _extract_source_snippets(messages: list[dict[str, str]]) -> list[tuple[int, str]]:
    """Extract `(source_num, clean_text)` pairs from `<untrusted_source>` or `[n]` blocks."""
    raw = str(messages[-1].get("content", "") if messages else "")
    pairs: list[tuple[int, str]] = []
    for m in _SOURCE_BLOCK_RE.finditer(raw):
        idx = int(m.group(1))
        body = " ".join(m.group(2).split())
        if body:
            pairs.append((idx, body))
    if not pairs:
        for m in _NUMBERED_BLOCK_RE.finditer(raw):
            idx = int(m.group(1))
            body = " ".join(m.group(2).split())
            if body:
                pairs.append((idx, body))
    return pairs


def _is_clean_prose_sentence(sentence: str) -> bool:
    """Return True if sentence reads as natural prose without PDF equation/quiz noise."""
    s = sentence.strip()
    if len(s) < 30 or not s[0].isupper():
        return False
    if _GARBLED_MATH_RE.search(s) or _QUIZ_HEADER_RE.search(s):
        return False
    alpha_chars = sum(1 for ch in s if ch.isalpha())
    return (alpha_chars / max(1, len(s))) >= 0.62


def _pick_relevant_sentences(question: str, passage: str, max_sentences: int = 2) -> str:
    """Select clean prose sentences from `passage` with highest keyword overlap to `question`."""
    q_words = {
        w
        for w in re.findall(r"[a-z0-9]{3,}", question.lower())
        if w not in {"what", "how", "why", "does", "the", "and", "for", "with", "that", "this"}
    }
    raw_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage)]
    clean_sents = [s for s in raw_sents if _is_clean_prose_sentence(s)]
    pool = clean_sents if clean_sents else [s for s in raw_sents if len(s) > 25 and not _QUIZ_HEADER_RE.search(s)]
    if not pool:
        return ""

    scored = []
    for pos, sent in enumerate(pool):
        s_words = set(re.findall(r"[a-z0-9]{3,}", sent.lower()))
        overlap = len(q_words & s_words)
        scored.append((overlap, -pos, sent))
    scored.sort(reverse=True)
    chosen = [item[2] for item in scored[:max_sentences]]
    return " ".join(chosen)


def stub_text_completion(model: str, messages: list[dict[str, str]]) -> tuple[str, int, int, float]:
    """Return clean stub plain-text completion without hitting external LLM APIs."""
    elapsed = _maybe_stub_sleep()
    question = _extract_question_from_messages(messages)

    if is_casual_greeting(question):
        text = (
            "Hello! I'm doing well — how can I help you today?\n\n"
            "I'm **VeriRAG**, an evidence-grounded research assistant. Ask me anything about "
            "**Information Theory, Error-Correcting Codes, Cryptography, or NIST standards**, and I'll look up relevant sections and cite the exact pages."
        )
        return text, 80, 42, elapsed

    sources = _extract_source_snippets(messages)
    if sources:
        idx, body = sources[0]
        excerpt = _pick_relevant_sentences(question, body, max_sentences=2)
        if excerpt:
            return f"{excerpt} [{idx}]", 120, 48, elapsed

    text = (
        f"I received your question about *{question}*.\n\n"
        "Right now the server is running in offline stub mode (`LLM_STUB=1`), so live LLM generation is paused. "
        "Restart `uvicorn` without `LLM_STUB` to get full synthesized answers from your configured Groq/Gemini model."
    )
    return text, 90, 40, elapsed


def stub_structured_completion(
    response_model: type[T],
    messages: list[dict[str, str]],
) -> tuple[T, str, int, int, float]:
    """Return deterministic schema-valid structured output for router/grader/generator/faithfulness/judge."""
    elapsed = _maybe_stub_sleep()
    name = response_model.__name__
    question = _extract_question_from_messages(messages)
    sources = _extract_source_snippets(messages)

    payload: dict[str, Any]
    if name == "RouterOutput":
        route = "direct" if is_casual_greeting(question) else "documents"
        reason = (
            "Casual greeting routed directly without retrieval."
            if route == "direct"
            else "Technical query routed to knowledge base retrieval."
        )
        payload = {"route": route, "reason": reason}
    elif name == "GraderOutput":
        useful = [idx for idx, _ in sources[:2]] or [1]
        payload = {
            "sufficient": True,
            "reason": "Retrieved passages cover relevant key terms.",
            "useful_chunk_numbers": useful,
            "false_premise": False,
        }
    elif name == "GenerateOutput":
        if sources:
            sections: list[tuple[int, str]] = []
            for idx, body in sources[:3]:
                snippet = _pick_relevant_sentences(question, body, max_sentences=2)
                if snippet:
                    sections.append((idx, snippet))

            if sections:
                lead_idx, lead_text = sections[0]
                parts = [f"{lead_text} [{lead_idx}]"]
                if len(sections) > 1:
                    bullets = [f"- {txt} [{i}]" for i, txt in sections[1:]]
                    parts.append("\n".join(bullets))
                payload = {
                    "answer": "\n\n".join(parts),
                    "cited": [i for i, _ in sections],
                }
            else:
                first_idx = sources[0][0]
                payload = {
                    "answer": (
                        f"I found source material related to **{question}** [{first_idx}], though the extracted text is mostly mathematical equations.\n\n"
                        "- Start the backend in live model mode (without `LLM_STUB=1`) so the LLM can interpret and explain the formulas cleanly."
                    ),
                    "cited": [first_idx],
                }
        else:
            payload = {
                "answer": f"No retrieved source passages were available to answer *{question}*.",
                "cited": [],
            }
    elif name == "FaithfulnessOutput":
        payload = {
            "claims": [{"claim": "Response summarizes retrieved passages accurately.", "supported": True}],
            "all_supported": True,
            "reason": "All claims trace directly to the retrieved source blocks.",
        }
    elif name == "JudgeOutput":
        payload = {
            "correct": 1,
            "correct_reason": "Stub judge marked correct.",
            "faithful": 1,
            "faithful_reason": "Stub judge marked faithful.",
            "refused": 0,
            "refusal_reason": "Answered directly in stub mode.",
        }
    else:
        payload = {}

    parsed = response_model.model_validate(payload)
    raw = json.dumps(payload)
    return parsed, raw, 140, 40, elapsed


def stub_pinecone_chunks(question: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Return synthetic chunks only when no local BM25 index is available (e.g. CI)."""
    return [
        {
            "chunk_id": f"stub_chunk_{i}",
            "score": round(0.95 - (i - 1) * 0.05, 3),
            "vector_score": round(0.95 - (i - 1) * 0.05, 3),
            "file_name": "stub_corpus.pdf",
            "title": "VeriRAG Demo Knowledge Base",
            "chapter": "Chapter 1: Reference Overview",
            "page_number": i,
            "page_start": i,
            "page_end": i,
            "text": (
                f"Reference passage {i} explaining concepts related to {question[:60]}. "
                "Local BM25 passages appear automatically once indexed."
            ),
            "math_heavy": False,
            "low_quality": False,
            "junk_ratio": 0.02,
        }
        for i in range(1, max(1, top_k) + 1)
    ]


def stub_web_chunks(question: str, max_results: int = 3) -> list[dict[str, Any]]:
    """Return deterministic synthetic web snippets for `LLM_STUB=1` mode."""
    return [
        {
            "chunk_id": f"stub_web_{i}",
            "source_type": "web",
            "url": f"https://csrc.nist.gov/stub/doc-{i}",
            "title": f"Stub NIST Reference {i}",
            "text": f"Stub web evidence {i} for '{question[:50]}'.",
            "score": 0.9,
        }
        for i in range(1, max(1, max_results) + 1)
    ]
