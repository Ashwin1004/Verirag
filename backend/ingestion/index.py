"""Pinecone indexing and JSONL persistence for ingested chunks."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from pinecone import Pinecone, ServerlessSpec
from pinecone.exceptions import NotFoundException
from tenacity import retry, stop_after_attempt, wait_exponential

from backend.ingestion.chunk import Chunk


def ensure_pinecone_index(
    pc: Pinecone,
    index_name: str,
    dimension: int,
    cloud: str,
    region: str,
) -> Any:
    """Return a ready Pinecone Index client, creating the index if missing.

    Raises ValueError if an existing index has a mismatched vector dimension.
    """
    existing = {idx.name for idx in pc.list_indexes()}
    if index_name in existing:
        desc = pc.describe_index(index_name)
        existing_dim = getattr(desc, "dimension", None)
        if existing_dim != dimension:
            raise ValueError(
                f"Pinecone index '{index_name}' already exists with dimension={existing_dim}, "
                f"but embedding model produces dimension={dimension}. "
                "Stopping without deleting the existing index."
            )
    else:
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=cloud, region=region),
        )
        for _ in range(60):
            desc = pc.describe_index(index_name)
            status = getattr(desc, "status", None)
            if getattr(status, "ready", False):
                break
            time.sleep(2)

    return pc.Index(index_name)


def clear_namespace(index: Any, namespace: str) -> None:
    """Delete all vectors inside `namespace`, ignoring missing-namespace 404s."""
    try:
        index.delete(delete_all=True, namespace=namespace)
    except NotFoundException:
        return


@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    reraise=True,
)
def _upsert_batch(index: Any, vectors: list[dict[str, Any]], namespace: str) -> None:
    """Upsert a single batch of vectors into Pinecone with retries."""
    index.upsert(vectors=vectors, namespace=namespace)


def upsert_chunks(
    index: Any,
    chunks: list[Chunk],
    embeddings: list[list[float]],
    namespace: str,
    batch_size: int = 100,
) -> int:
    """Upsert chunks and embeddings into Pinecone in batches.

    Returns total number of upserted vectors.
    """
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings lengths must match")

    total = 0
    for start in range(0, len(chunks), batch_size):
        batch_chunks = chunks[start : start + batch_size]
        batch_vecs = embeddings[start : start + batch_size]
        payload = [
            {
                "id": chunk.chunk_id,
                "values": vec,
                "metadata": {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "file_name": chunk.file_name,
                    "title": chunk.title,
                    "chapter": chunk.chapter,
                    "page_number": chunk.page_number,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "page_label": chunk.page_label,
                    "token_count": chunk.token_count,
                    "junk_ratio": chunk.junk_ratio,
                    "math_heavy": chunk.math_heavy,
                    "low_quality": chunk.low_quality,
                    "text": chunk.text,
                },
            }
            for chunk, vec in zip(batch_chunks, batch_vecs)
        ]
        _upsert_batch(index, payload, namespace=namespace)
        total += len(payload)

    return total


def write_chunks_jsonl(chunks: list[Chunk], output_path: Path) -> None:
    """Write all chunks as JSON lines to `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            record = {
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "file_name": chunk.file_name,
                "title": chunk.title,
                "chapter": chunk.chapter,
                "page_number": chunk.page_number,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "page_label": chunk.page_label,
                "chunk_index": chunk.chunk_index,
                "token_count": chunk.token_count,
                "junk_ratio": chunk.junk_ratio,
                "math_heavy": chunk.math_heavy,
                "low_quality": chunk.low_quality,
                "text": chunk.text,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
