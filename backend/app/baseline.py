"""Baseline (plain vector-search + single-pass generation) RAG pipeline."""

from __future__ import annotations

import re
import time
from typing import Any

from pinecone import Pinecone

from backend.app.config import Settings, get_settings
from backend.app.llm import complete_text
from backend.app.retrieval.embeddings import embed_query
from backend.app.stub import is_stub_mode, stub_pinecone_chunks

_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def format_page_range(page_start: int, page_end: int) -> str:
    """Format a page number or inclusive page range for display."""
    if page_start == page_end:
        return f"p.{page_start}"
    return f"pp.{page_start}-{page_end}"


def format_citation_label(citation: dict[str, Any]) -> str:
    """Format a citation entry with chapter title, page range, and quality flags."""
    chapter = str(citation.get("chapter") or "").strip()
    file_name = str(citation.get("file_name") or "unknown")
    loc = chapter if chapter else file_name
    p_start = int(citation.get("page_start") or 0)
    p_end = int(citation.get("page_end") or p_start)
    pages = format_page_range(p_start, p_end)

    flags: list[str] = []
    if citation.get("math_heavy"):
        flags.append("(math-heavy)")
    if citation.get("low_quality"):
        flags.append("(low-quality)")
    flag_str = f" {' '.join(flags)}" if flags else ""
    return f"[{citation['n']}] {loc}, {pages}{flag_str} ({file_name})"


def retrieve_baseline_chunks(
    question: str,
    top_k: int | None = None,
    namespace: str | None = None,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top-k chunks from Pinecone vector search without filtering."""
    cfg = settings or get_settings()
    k = top_k or cfg.TOP_K_RERANK
    ns = namespace or cfg.PINECONE_NAMESPACE

    query_vec = embed_query(question, model_name=cfg.EMBEDDING_MODEL)
    if is_stub_mode(cfg):
        from backend.app.retrieval.bm25 import default_bm25_paths, search_bm25

        c_path, b_path = default_bm25_paths(cfg)
        if b_path.exists() and c_path.exists():
            bm25_hits = search_bm25(question, top_k=k, bm25_path=b_path, chunks_path=c_path, settings=cfg)
            if bm25_hits:
                return bm25_hits
        return stub_pinecone_chunks(question, top_k=k)
    pc = Pinecone(api_key=cfg.PINECONE_API_KEY)
    index = pc.Index(cfg.PINECONE_INDEX)
    resp = index.query(
        vector=query_vec,
        top_k=k,
        namespace=ns,
        include_metadata=True,
    )

    chunks: list[dict[str, Any]] = []
    for match in getattr(resp, "matches", []) or []:
        meta = getattr(match, "metadata", {}) or {}
        p_num = int(meta.get("page_number") or 0)
        p_start = int(meta.get("page_start") or p_num)
        p_end = int(meta.get("page_end") or p_start)
        chunks.append(
            {
                "chunk_id": str(meta.get("chunk_id") or getattr(match, "id", "")),
                "score": float(getattr(match, "score", 0.0) or 0.0),
                "file_name": str(meta.get("file_name") or ""),
                "title": str(meta.get("title") or ""),
                "chapter": str(meta.get("chapter") or ""),
                "page_number": p_num,
                "page_start": p_start,
                "page_end": p_end,
                "text": str(meta.get("text") or ""),
                "math_heavy": bool(meta.get("math_heavy", False)),
                "low_quality": bool(meta.get("low_quality", False)),
                "junk_ratio": float(meta.get("junk_ratio", 0.0) or 0.0),
            }
        )
    return chunks


def build_baseline_prompt(
    question: str,
    chunks: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Build chat messages with numbered context blocks `[1]..[n]` for plain RAG."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        chapter = chunk.get("chapter") or "Unknown Chapter"
        p_start = int(chunk.get("page_start") or chunk.get("page_number") or 0)
        p_end = int(chunk.get("page_end") or p_start)
        page_str = format_page_range(p_start, p_end)
        header = f"[{idx}] Chapter: {chapter} ({page_str}) | File: {chunk.get('file_name', '')}"
        blocks.append(f"{header}\n{chunk.get('text', '')}")

    context_text = "\n\n---\n\n".join(blocks) if blocks else "(No context retrieved.)"
    system_prompt = (
        "You are a helpful assistant answering questions from the provided textbook excerpts. "
        "Use the context below to answer the question clearly and accurately, and cite supporting "
        "excerpts inline with [n] markers (for example [1] or [2]). "
        "If the provided context does not contain the information needed to answer, say so."
    )
    user_prompt = f"Context:\n{context_text}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def parse_citations(
    answer_text: str,
    chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Extract cited chunk metadata in order of `[n]` marker appearance in `answer_text`."""
    citations: list[dict[str, Any]] = []
    seen: set[int] = set()

    for match in _CITATION_GROUP_RE.finditer(answer_text):
        for raw_num in match.group(1).split(","):
            num = int(raw_num.strip())
            if num in seen or num < 1 or num > len(chunks):
                continue
            seen.add(num)
            chunk = chunks[num - 1]
            p_start = int(chunk.get("page_start") or chunk.get("page_number") or 0)
            p_end = int(chunk.get("page_end") or p_start)
            citations.append(
                {
                    "n": num,
                    "file_name": chunk.get("file_name", ""),
                    "chapter": chunk.get("chapter", ""),
                    "page_start": p_start,
                    "page_end": p_end,
                    "chunk_id": chunk.get("chunk_id", ""),
                    "text": chunk.get("text", ""),
                    "math_heavy": bool(chunk.get("math_heavy", False)),
                    "low_quality": bool(chunk.get("low_quality", False)),
                }
            )
    return citations


def answer(
    question: str,
    *,
    top_k: int | None = None,
    namespace: str | None = None,
    use_cache: bool = True,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run the baseline RAG pipeline (vector search + single LLM generation) for `question`."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()

    chunks = retrieve_baseline_chunks(
        question,
        top_k=top_k,
        namespace=namespace,
        settings=cfg,
    )
    messages = build_baseline_prompt(question, chunks)
    llm_res = complete_text(
        messages,
        role="pipeline",
        use_cache=use_cache,
        settings=cfg,
    )
    citations = parse_citations(llm_res.content, chunks)
    total_latency = round(time.perf_counter() - t0, 4)

    return {
        "answer": llm_res.content,
        "citations": citations,
        "retrieved_chunks": chunks,
        "latency_s": total_latency,
        "prompt_tokens": llm_res.prompt_tokens,
        "completion_tokens": llm_res.completion_tokens,
        "reasoning_tokens": llm_res.reasoning_tokens,
        "cache_hit": llm_res.cache_hit,
    }


def answer_closedbook(
    question: str,
    *,
    use_cache: bool = True,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run closed-book generation (same pipeline model, no retrieval, no context)."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant answering questions on information theory, "
                "coding, and cryptography. Answer concisely and accurately."
            ),
        },
        {"role": "user", "content": f"Question: {question}"},
    ]
    llm_res = complete_text(
        messages,
        role="pipeline",
        use_cache=use_cache,
        settings=cfg,
    )
    return {
        "answer": llm_res.content,
        "citations": [],
        "retrieved_chunks": [],
        "latency_s": round(time.perf_counter() - t0, 4),
        "prompt_tokens": llm_res.prompt_tokens,
        "completion_tokens": llm_res.completion_tokens,
        "reasoning_tokens": llm_res.reasoning_tokens,
        "cache_hit": llm_res.cache_hit,
    }


def answer_hybrid(
    question: str,
    *,
    use_cache: bool = True,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run hybrid+rerank retrieval with the exact same baseline prompt and parsing."""
    from backend.app.retrieval.retrieve import retrieve

    t0 = time.perf_counter()
    cfg = settings or get_settings()
    chunks, ret_info = retrieve(
        question,
        mode="hybrid_rerank",
        use_cache=use_cache,
        settings=cfg,
    )
    messages = build_baseline_prompt(question, chunks)
    llm_res = complete_text(
        messages,
        role="pipeline",
        use_cache=use_cache,
        settings=cfg,
    )
    citations = parse_citations(llm_res.content, chunks)
    return {
        "answer": llm_res.content,
        "citations": citations,
        "retrieved_chunks": chunks,
        "retrieval_info": ret_info,
        "latency_s": round(time.perf_counter() - t0, 4),
        "prompt_tokens": llm_res.prompt_tokens,
        "completion_tokens": llm_res.completion_tokens,
        "reasoning_tokens": llm_res.reasoning_tokens,
        "cache_hit": llm_res.cache_hit,
    }
