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
    r"good\s+(?:morning|afternoon|evening)|how\s+are\s+you)\b[!?.\s]*$",
    re.IGNORECASE,
)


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
    """Extract clean user question text from prompt message wrapper."""
    raw = str(messages[-1].get("content", "") if messages else "").strip()
    m = re.search(r"Question:\s*(.+?)(?:\n\n|$)", raw, re.DOTALL)
    return m.group(1).strip() if m else raw


def _is_greeting_question(question: str) -> bool:
    """Return True for short conversational greetings/pleasantries."""
    return bool(_GREETING_RE.match((question or "").strip()))


def stub_text_completion(model: str, messages: list[dict[str, str]]) -> tuple[str, int, int, float]:
    """Return deterministic stub plain-text completion without hitting external LLM APIs."""
    elapsed = _maybe_stub_sleep()
    sys_msg = str(messages[0].get("content", "") if messages else "").lower()
    question = _extract_question_from_messages(messages)

    if "without using external" in sys_msg or "concise" in sys_msg or _is_greeting_question(question):
        if _is_greeting_question(question):
            text = (
                "Hi! I'm **VeriRAG** (currently running in **offline stub mode** — no real LLM calls are made).\n\n"
                "- Ask any question about Information Theory, Coding, Cryptography, or NIST standards to preview the full self-correcting RAG pipeline.\n"
                "- To get real AI answers grounded in your textbook/Pinecone index, unset `LLM_STUB` before starting the backend."
            )
        else:
            text = (
                f"**Direct Answer (Offline Stub Mode)**\n\n"
                f"You asked: *{question}*. This is a direct conversational reply without document retrieval; unset `LLM_STUB` to query your live model."
            )
        return text, 80, 42, elapsed

    text = f"Stub response grounded in retrieved context [1]. Query length={len(question)}."
    return text, 120, 32, elapsed


def stub_structured_completion(
    response_model: type[T],
    messages: list[dict[str, str]],
) -> tuple[T, str, int, int, float]:
    """Return deterministic schema-valid structured output for router/grader/generator/faithfulness/judge."""
    elapsed = _maybe_stub_sleep()
    name = response_model.__name__
    question = _extract_question_from_messages(messages)

    payload: dict[str, Any]
    if name == "RouterOutput":
        route = "direct" if _is_greeting_question(question) else "documents"
        reason = (
            "Greeting or conversational small talk handled directly without retrieval."
            if route == "direct"
            else "Stub router selected document retrieval."
        )
        payload = {"route": route, "reason": reason}
    elif name == "GraderOutput":
        payload = {
            "sufficient": True,
            "reason": "Stub grader accepted retrieved evidence.",
            "useful_chunk_numbers": [1],
            "false_premise": False,
        }
    elif name == "GenerateOutput":
        q_clean = question.rstrip("?.").strip() or "your topic"
        payload = {
            "answer": (
                f"**Summary (Offline Stub Mode)**\n\n"
                f"In stub mode, external LLM synthesis is bypassed; the retriever surfaced relevant reference material for *{q_clean}* [1].\n\n"
                f"- **What ran:** Query embedding, hybrid vector/BM25 retrieval, grading, faithfulness check, and confidence scoring all executed live.\n"
                f"- **To see real textbook answers:** Restart `uvicorn` without `LLM_STUB=1`."
            ),
            "cited": [1],
        }
    elif name == "FaithfulnessOutput":
        payload = {
            "claims": [{"claim": "Offline stub pipeline response verified.", "supported": True}],
            "all_supported": True,
            "reason": "All claims supported by source [1] (stub).",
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
    """Return deterministic synthetic textbook/NIST chunks for offline load tests."""
    return [
        {
            "chunk_id": f"stub_chunk_{i}",
            "score": round(0.95 - (i - 1) * 0.05, 3),
            "vector_score": round(0.95 - (i - 1) * 0.05, 3),
            "file_name": "stub_corpus.pdf",
            "title": "VeriRAG Stub Knowledge Base",
            "chapter": "Offline Stub Reference",
            "page_number": i,
            "page_start": i,
            "page_end": i,
            "text": (
                f"Stub reference passage {i} for query '{question[:60]}'. "
                "Start the backend without LLM_STUB=1 to retrieve real passages from your index."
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
