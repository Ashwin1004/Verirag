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
    r"^\s*(?:hi+|hii+|hello+|hey+|hola|howdy|yo|sup|greetings|thanks?|thank\s+you|"
    r"good\s+(?:morning|afternoon|evening)|how\s+are\s+you(?:\s+doing)?)\b[!?.\s]*$",
    re.IGNORECASE,
)

_SOURCE_BLOCK_RE = re.compile(
    r'<untrusted_source\s+id="(\d+)"[^>]*>\s*(.*?)\s*</untrusted_source>',
    re.DOTALL,
)
_NUMBERED_BLOCK_RE = re.compile(r"(?:^|\n)\[(\d+)\]\s+[^\n]+\n(.*?)(?=\n\[(\d+)\]\s|\Z)", re.DOTALL)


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


def _is_greeting_question(question: str) -> bool:
    """Return True for short conversational greetings/pleasantries."""
    return bool(_GREETING_RE.match((question or "").strip()))


def _pick_relevant_sentences(question: str, passage: str, max_sentences: int = 2) -> str:
    """Select sentences from `passage` with highest keyword overlap to `question`."""
    q_words = {w for w in re.findall(r"[a-z0-9]{3,}", question.lower()) if w not in {"what", "how", "why", "does", "the", "and", "for"}}
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage) if len(s.strip()) > 20]
    if not sents:
        return passage[:260].strip()
    scored = []
    for pos, sent in enumerate(sents):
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

    if _is_greeting_question(question):
        text = (
            "Hello! How can I help you today?\n\n"
            "I'm **VeriRAG**, an evidence-grounded research assistant. Ask me any question about **Information Theory, Error-Correcting Codes, Cryptography, or NIST standards**, and I'll retrieve relevant passages, verify support, and cite the exact pages."
        )
        return text, 80, 42, elapsed

    sources = _extract_source_snippets(messages)
    if sources:
        idx, body = sources[0]
        excerpt = _pick_relevant_sentences(question, body, max_sentences=2)
        text = f"{excerpt} [{idx}]"
        return text, 120, 48, elapsed

    text = (
        f"I received your question: *{question}*.\n\n"
        "- No external LLM call was made because `LLM_STUB=1` is active.\n"
        "- Unset `LLM_STUB` in your terminal to generate full live answers from Groq/Gemini."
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
        route = "direct" if _is_greeting_question(question) else "documents"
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
            cited_nums: list[int] = []
            bullets: list[str] = []
            for idx, body in sources[:2]:
                snippet = _pick_relevant_sentences(question, body, max_sentences=2)
                if snippet:
                    cited_nums.append(idx)
                    bullets.append(f"- {snippet} [{idx}]")
            lead_idx, lead_body = sources[0]
            lead = _pick_relevant_sentences(question, lead_body, max_sentences=1)
            answer_parts = [f"{lead} [{lead_idx}]"]
            if len(bullets) > 1:
                answer_parts.append("### Supporting Context\n\n" + "\n".join(bullets[1:]))
            payload = {
                "answer": "\n\n".join(answer_parts),
                "cited": cited_nums or [1],
            }
        else:
            payload = {
                "answer": f"No retrieved source passages were available to answer *{question}* [1].",
                "cited": [1],
            }
    elif name == "FaithfulnessOutput":
        payload = {
            "claims": [{"claim": "Response quotes and summarizes retrieved passages accurately.", "supported": True}],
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
                f"Reference passage {i} related to '{question[:60]}'. "
                "Local BM25 passages will appear automatically once indexed."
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
