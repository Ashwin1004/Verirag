"""Open-corpus ingestion CLI (`data/open/documents/` -> `data/open/` + Pinecone `open-nist`)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

from rich.console import Console

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import get_settings
from backend.app.retrieval.bm25 import build_bm25_index
from backend.app.retrieval.embeddings import embed_documents, get_embedding_dimension
from backend.ingestion.chunk import chunk_pages
from backend.ingestion.clean import CleanStats, clean_document_pages
from backend.ingestion.index import (
    clear_namespace,
    ensure_pinecone_index,
    upsert_chunks,
    write_chunks_jsonl,
)
from backend.ingestion.parse import parse_directory

console = Console()


def ingest_open_corpus(
    *,
    input_dir: Path | None = None,
    out_dir: Path | None = None,
    namespace: str | None = None,
    apply: bool = False,
    reset: bool = False,
) -> dict[str, Any]:
    """Parse, clean, chunk, and build local BM25 for open NIST PDFs; write Pinecone only with `--apply`."""
    t0 = time.perf_counter()
    cfg = get_settings()
    src_dir = input_dir or (cfg.DATA_DIR / "open" / "documents")
    target_dir = out_dir or (cfg.DATA_DIR / "open")
    target_ns = namespace or cfg.OPEN_PINECONE_NAMESPACE

    if not src_dir.exists():
        raise FileNotFoundError(
            f"Open corpus folder not found: {src_dir}. Add public-domain NIST PDFs there first."
        )

    pages, parse_stats = parse_directory(
        src_dir,
        skip_front_back_matter=False,
        max_empty_ratio=cfg.EMPTY_PAGE_MAX_RATIO,
    )
    if parse_stats.documents == 0:
        raise RuntimeError(f"No PDF files found in {src_dir}")

    clean_stats = CleanStats()
    cleaned_pages = clean_document_pages(
        pages,
        remove_references=False,
        stats_out=clean_stats,
    )
    chunks = chunk_pages(
        cleaned_pages,
        chunk_size=cfg.CHUNK_SIZE,
        chunk_overlap=cfg.CHUNK_OVERLAP,
        encoding_name=cfg.TIKTOKEN_ENCODING,
        math_heavy_ratio=cfg.MATH_HEAVY_SYMBOL_RATIO,
        low_quality_ratio=cfg.LOW_QUALITY_JUNK_RATIO,
    )
    if not chunks:
        raise RuntimeError("No chunks produced from open-corpus PDFs.")

    target_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = target_dir / "chunks.jsonl"
    bm25_path = target_dir / "bm25.pkl"
    write_chunks_jsonl(chunks, chunks_path)
    build_bm25_index(chunks_path=chunks_path, bm25_path=bm25_path, settings=cfg)

    upserted = 0
    if apply:
        if not cfg.PINECONE_API_KEY.strip() or not cfg.PINECONE_INDEX.strip():
            raise RuntimeError("PINECONE_API_KEY and PINECONE_INDEX must be set when using --apply.")
        from pinecone import Pinecone

        dim = get_embedding_dimension(cfg.EMBEDDING_MODEL)
        embeddings = embed_documents(
            [c.text for c in chunks],
            model_name=cfg.EMBEDDING_MODEL,
            batch_size=cfg.EMBEDDING_BATCH_SIZE,
        )
        pc = Pinecone(api_key=cfg.PINECONE_API_KEY)
        index = ensure_pinecone_index(
            pc=pc,
            index_name=cfg.PINECONE_INDEX,
            dimension=dim,
            cloud=cfg.PINECONE_CLOUD,
            region=cfg.PINECONE_REGION,
        )
        if reset:
            clear_namespace(index, namespace=target_ns)
        upserted = upsert_chunks(
            index=index,
            chunks=chunks,
            embeddings=embeddings,
            namespace=target_ns,
            batch_size=cfg.PINECONE_UPSERT_BATCH_SIZE,
        )

    return {
        "documents": parse_stats.documents,
        "pages": len(cleaned_pages),
        "chunks": len(chunks),
        "namespace": target_ns,
        "chunks_jsonl": str(chunks_path),
        "bm25_pkl": str(bm25_path),
        "applied_pinecone": apply,
        "upserted_vectors": upserted,
        "time_s": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest open NIST documents for VeriRAG public demo")
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--namespace", type=str, default=None)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually embed and upsert vectors to Pinecone (without --apply, runs local dry-run only).",
    )
    parser.add_argument("--reset", action="store_true", help="Clear target namespace before upserting.")
    args = parser.parse_args()

    summary = ingest_open_corpus(
        input_dir=args.input_dir,
        out_dir=args.out_dir,
        namespace=args.namespace,
        apply=args.apply,
        reset=args.reset,
    )
    console.print(summary)
    if not args.apply:
        console.print("[yellow]Dry-run complete (local BM25 built; pass --apply to write Pinecone).[/yellow]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
