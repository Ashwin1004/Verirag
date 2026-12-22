"""Ingestion CLI for parsing, cleaning, chunking, embedding, and indexing PDFs."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from pinecone import Pinecone
from rich.console import Console
from rich.table import Table

from backend.app.config import ROOT_DIR, get_settings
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


def derive_namespace(
    embedding_model: str, chunk_size: int, overlap: int, explicit: str | None = None
) -> str:
    """Return an explicit namespace or derive one from embedding and chunking settings."""
    if explicit and explicit.strip():
        return explicit.strip()
    settings = get_settings()
    if (
        embedding_model == settings.EMBEDDING_MODEL
        and chunk_size == settings.CHUNK_SIZE
        and overlap == settings.CHUNK_OVERLAP
    ):
        return settings.PINECONE_NAMESPACE
    short = embedding_model.split("/")[-1].replace("-en-v1.5", "").lower()
    return f"{short}_c{chunk_size}_o{overlap}"


def run_ingestion(
    input_dir: Path,
    chunk_size: int,
    overlap: int,
    namespace: str | None = None,
    embedding_model: str | None = None,
    reset: bool = False,
) -> dict[str, object]:
    """Run the full PDF ingestion pipeline and return summary statistics."""
    t0 = time.perf_counter()
    settings = get_settings()
    model_name = embedding_model or settings.EMBEDDING_MODEL
    target_ns = derive_namespace(model_name, chunk_size, overlap, explicit=namespace)

    if not settings.PINECONE_API_KEY.strip():
        raise RuntimeError("PINECONE_API_KEY is missing in .env")
    if not settings.PINECONE_INDEX.strip():
        raise RuntimeError("PINECONE_INDEX is missing in .env")

    dim = get_embedding_dimension(model_name)
    console.print(
        f"[cyan]Embedding model:[/cyan] {model_name} (dim={dim}) | "
        f"[cyan]Namespace:[/cyan] {target_ns}"
    )

    pages, parse_stats = parse_directory(
        input_dir,
        skip_front_back_matter=settings.SKIP_FRONT_BACK_MATTER,
        max_empty_ratio=settings.EMPTY_PAGE_MAX_RATIO,
    )
    if parse_stats.documents == 0:
        raise RuntimeError(f"No PDF files found in {input_dir}")

    console.print(
        f"[cyan]Text check:[/cyan] {parse_stats.extractable_pages}/{parse_stats.total_pages} "
        f"extractable pages ({parse_stats.skipped_empty_pages} empty, "
        f"{parse_stats.empty_ratio:.2%})"
    )
    if parse_stats.dropped_ranges:
        console.print("[yellow]Dropped front/back matter:[/yellow]")
        for rng in parse_stats.dropped_ranges:
            console.print(f"  - {rng}")

    clean_stats = CleanStats()
    cleaned_pages = clean_document_pages(
        pages, remove_references=settings.REMOVE_REFERENCES, stats_out=clean_stats
    )
    console.print(
        f"[cyan]Junk-line filter:[/cyan] dropped {clean_stats.dropped_junk_lines} lines"
    )
    chunks = chunk_pages(
        cleaned_pages,
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        encoding_name=settings.TIKTOKEN_ENCODING,
        math_heavy_ratio=settings.MATH_HEAVY_SYMBOL_RATIO,
        low_quality_ratio=settings.LOW_QUALITY_JUNK_RATIO,
    )
    if not chunks:
        raise RuntimeError("No chunks were produced from the parsed documents.")

    math_heavy_count = sum(1 for c in chunks if c.math_heavy)
    low_quality_count = sum(1 for c in chunks if c.low_quality)

    embeddings = embed_documents(
        [c.text for c in chunks],
        model_name=model_name,
        batch_size=settings.EMBEDDING_BATCH_SIZE,
    )

    pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    index = ensure_pinecone_index(
        pc=pc,
        index_name=settings.PINECONE_INDEX,
        dimension=dim,
        cloud=settings.PINECONE_CLOUD,
        region=settings.PINECONE_REGION,
    )
    if reset:
        console.print(f"[yellow]Resetting Pinecone namespace '{target_ns}'...[/yellow]")
        clear_namespace(index, namespace=target_ns)

    upserted = upsert_chunks(
        index=index,
        chunks=chunks,
        embeddings=embeddings,
        namespace=target_ns,
        batch_size=settings.PINECONE_UPSERT_BATCH_SIZE,
    )

    chunks_path = settings.PROCESSED_DIR / "chunks.jsonl"
    write_chunks_jsonl(chunks, chunks_path)
    bm25_path = settings.PROCESSED_DIR / "bm25.pkl"
    build_bm25_index(chunks_path=chunks_path, bm25_path=bm25_path, settings=settings)

    elapsed = time.perf_counter() - t0
    avg_tokens = sum(c.token_count for c in chunks) / len(chunks)

    summary: dict[str, object] = {
        "documents": parse_stats.documents,
        "total_pages": parse_stats.total_pages,
        "extractable_pages": parse_stats.extractable_pages,
        "kept_pages": len(cleaned_pages),
        "skipped_empty_pages": parse_stats.skipped_empty_pages,
        "dropped_ranges": "; ".join(parse_stats.dropped_ranges) or "none",
        "dropped_junk_lines": clean_stats.dropped_junk_lines,
        "chunks": len(chunks),
        "math_heavy_chunks": math_heavy_count,
        "low_quality_chunks": low_quality_count,
        "upserted": upserted,
        "avg_chunk_tokens": round(avg_tokens, 1),
        "pinecone_index": f"{settings.PINECONE_INDEX} (dim={dim}, metric=cosine)",
        "namespace": target_ns,
        "chunks_jsonl": str(chunks_path),
        "time_s": round(elapsed, 2),
    }

    table = Table(title="VeriRAG Ingestion Summary")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    for key, value in summary.items():
        table.add_row(str(key), str(value))
    console.print(table)
    return summary


def main() -> int:
    """Parse CLI arguments and run the ingestion pipeline."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Ingest PDFs into Pinecone and chunks.jsonl")
    parser.add_argument(
        "--path",
        type=Path,
        default=ROOT_DIR / "data" / "documents",
        help="Directory containing input PDF files.",
    )
    parser.add_argument("--chunk-size", type=int, default=settings.CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=settings.CHUNK_OVERLAP)
    parser.add_argument("--namespace", type=str, default=None)
    parser.add_argument("--embedding-model", type=str, default=settings.EMBEDDING_MODEL)
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear the target Pinecone namespace before upserting.",
    )
    parser.add_argument(
        "--build-bm25",
        action="store_true",
        help="Build data/processed/bm25.pkl from existing chunks.jsonl without re-ingesting.",
    )
    args = parser.parse_args()

    if args.build_bm25:
        _, indexed_chunks = build_bm25_index(settings=settings)
        console.print(f"[green]Built BM25 index for {len(indexed_chunks)} chunks.[/green]")
        return 0

    input_path = args.path if args.path.is_absolute() else (ROOT_DIR / args.path)
    run_ingestion(
        input_dir=input_path,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        namespace=args.namespace,
        embedding_model=args.embedding_model,
        reset=args.reset,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
