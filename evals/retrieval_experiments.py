"""Retrieval-only benchmark experiments (no generation LLM, no judge calls)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pinecone import Pinecone
from rich.console import Console
from rich.table import Table

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import Settings, get_settings  # noqa: E402
from backend.app.retrieval.embeddings import embed_documents, get_embedding_dimension  # noqa: E402
from backend.app.retrieval.retrieve import RetrievalMode, retrieve  # noqa: E402
from backend.ingestion.chunk import chunk_pages  # noqa: E402
from backend.ingestion.clean import clean_document_pages  # noqa: E402
from backend.ingestion.index import clear_namespace, ensure_pinecone_index, upsert_chunks  # noqa: E402
from backend.ingestion.parse import parse_directory  # noqa: E402
from evals.dataset import load_eval_dataset, parse_source_pages  # noqa: E402
from evals.metrics import bootstrap_ci  # noqa: E402

console = Console()
RETRIEVAL_MD_PATH = ROOT_DIR / "evals" / "results" / "retrieval_experiments.md"


def _normalize_ws(text: str) -> str:
    """Collapse internal whitespace."""
    return " ".join((text or "").split())


def chunk_is_gold(row: dict[str, Any], chunk: dict[str, Any]) -> bool:
    """Return True if `chunk` overlaps gold pages or contains gold evidence."""
    gold_start = int(row.get("page_start") or 0)
    gold_end = int(row.get("page_end") or gold_start)
    if gold_start == 0 and row.get("source_pages"):
        gold_start, gold_end = parse_source_pages(str(row["source_pages"]))

    c_start = int(chunk.get("page_start") or chunk.get("page_number") or 0)
    c_end = int(chunk.get("page_end") or c_start)
    if gold_start > 0 and c_start > 0 and c_end >= gold_start and c_start <= gold_end:
        return True

    ev = _normalize_ws(str(row.get("evidence") or ""))
    if ev and len(ev) >= 12 and ev in _normalize_ws(str(chunk.get("text") or "")):
        return True
    return False


def evaluate_retrieval_mode(
    rows: list[dict[str, Any]],
    mode: RetrievalMode,
    *,
    namespace: str | None = None,
    bm25_path: Path | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Compute `hit@5`, `MRR`, and average first gold rank (with 95% bootstrap CIs) for `mode`."""
    hits: list[int] = []
    mrrs: list[float] = []
    gold_ranks: list[int] = []

    for row in rows:
        chunks, _info = retrieve(
            str(row["question"]),
            mode=mode,
            namespace=namespace,
            bm25_path=bm25_path,
            settings=settings,
        )
        first_rank: int | None = None
        for rank, chunk in enumerate(chunks[:5], start=1):
            if chunk_is_gold(row, chunk):
                first_rank = rank
                break

        if first_rank is not None:
            hits.append(1)
            mrrs.append(1.0 / first_rank)
            gold_ranks.append(first_rank)
        else:
            hits.append(0)
            mrrs.append(0.0)

    n = len(rows)
    return {
        "mode": mode,
        "n": n,
        "hit_at_5": (sum(hits) / n) if n else 0.0,
        "hit_ci": bootstrap_ci(hits),
        "mrr": (sum(mrrs) / n) if n else 0.0,
        "mrr_ci": bootstrap_ci(mrrs),
        "avg_gold_rank": (sum(gold_ranks) / len(gold_ranks)) if gold_ranks else None,
        "gold_hits": len(gold_ranks),
    }


def _fmt_rate_ci(val: float, ci: tuple[float, float] | None, n: int) -> str:
    """Format metric rate with 95% CI and n."""
    pct = f"{val * 100:.1f}%"
    if ci is not None and n >= 2:
        pct = f"{pct} [{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"
    return f"{pct} (n={n})"


def write_retrieval_markdown(
    results: list[dict[str, Any]],
    out_path: Path = RETRIEVAL_MD_PATH,
) -> None:
    """Write `evals/results/retrieval_experiments.md` with honest test-split optimism disclosure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# VeriRAG Retrieval-Only Experiments",
        "",
        "> **Methodological Note:** Because this experiment evaluates all kept `book` questions "
        "(combined `dev` + `test` splits, no generation or judge calls) to select `RETRIEVAL_MODE`, "
        "retrieval hit rates reported on the `test` split are optimistic. End-to-end answer metrics "
        "and prompts are NOT tuned on the `test` split.",
        "",
        "| Mode | n | Hit@5 (95% CI) | MRR (95% CI) | Avg First Gold Rank (hits) |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for r in results:
        rank_str = (
            f"{r['avg_gold_rank']:.2f} (n={r['gold_hits']})"
            if r["avg_gold_rank"] is not None
            else "—"
        )
        lines.append(
            f"| {r['mode']} | {r['n']} | "
            f"{_fmt_rate_ci(r['hit_at_5'], r['hit_ci'], r['n'])} | "
            f"{_fmt_rate_ci(r['mrr'], r['mrr_ci'], r['n'])} | "
            f"{rank_str} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_chunk_size_sweep(
    chunk_sizes: list[int],
    *,
    allow_pinecone_writes: bool = False,
    docs_dir: Path = ROOT_DIR / "data" / "documents",
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Optional sweep across chunk sizes (15% overlap), gated by `--allow-pinecone-writes`."""
    cfg = settings or get_settings()
    pages, _ = parse_directory(docs_dir, skip_front_back_matter=cfg.SKIP_FRONT_BACK_MATTER)
    cleaned = clean_document_pages(pages, remove_references=cfg.REMOVE_REFERENCES)

    plans: list[tuple[int, int, str, list[Any]]] = []
    total_vecs = 0
    for csize in chunk_sizes:
        ov = max(1, round(csize * 0.15))
        ns = f"bge-small_c{csize}_o{ov}"
        chunks = chunk_pages(cleaned, chunk_size=csize, chunk_overlap=ov, encoding_name=cfg.TIKTOKEN_ENCODING)
        plans.append((csize, ov, ns, chunks))
        total_vecs += len(chunks)
        console.print(f"[cyan]Chunk size {csize} (overlap {ov}, ns={ns}):[/cyan] {len(chunks)} vectors")

    console.print(f"[yellow]Expected total Pinecone write vectors: {total_vecs}[/yellow]")
    if not allow_pinecone_writes:
        raise RuntimeError(
            "Dry preview only. Re-run with --allow-pinecone-writes to write sweep namespaces to Pinecone."
        )

    pc = Pinecone(api_key=cfg.PINECONE_API_KEY)
    dim = get_embedding_dimension(cfg.EMBEDDING_MODEL)
    index = ensure_pinecone_index(
        pc=pc,
        index_name=cfg.PINECONE_INDEX,
        dimension=dim,
        cloud=cfg.PINECONE_CLOUD,
        region=cfg.PINECONE_REGION,
    )
    book_rows = load_eval_dataset(split="all", category="book")
    sweep_out: list[dict[str, Any]] = []
    for csize, ov, ns, chunks in plans:
        vecs = embed_documents([c.text for c in chunks], model_name=cfg.EMBEDDING_MODEL, batch_size=cfg.EMBEDDING_BATCH_SIZE)
        clear_namespace(index, namespace=ns)
        upsert_chunks(index=index, chunks=chunks, embeddings=vecs, namespace=ns, batch_size=cfg.PINECONE_UPSERT_BATCH_SIZE)
        res = evaluate_retrieval_mode(book_rows, mode="hybrid_rerank", namespace=ns, settings=cfg)
        res["mode"] = f"c{csize}_o{ov} ({ns})"
        sweep_out.append(res)
    return sweep_out


def run_embedding_sweep(
    *,
    allow_pinecone_writes: bool = False,
    docs_dir: Path = ROOT_DIR / "data" / "documents",
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Optional BGE-base (768-dim) comparison in separate index `verirag-768`, gated by `--allow-pinecone-writes`."""
    cfg = settings or get_settings()
    model_768 = "BAAI/bge-base-en-v1.5"
    index_768 = "verirag-768"
    ns_768 = f"bge-base_c{cfg.CHUNK_SIZE}_o{cfg.CHUNK_OVERLAP}"

    pages, _ = parse_directory(docs_dir, skip_front_back_matter=cfg.SKIP_FRONT_BACK_MATTER)
    cleaned = clean_document_pages(pages, remove_references=cfg.REMOVE_REFERENCES)
    chunks = chunk_pages(
        cleaned,
        chunk_size=cfg.CHUNK_SIZE,
        chunk_overlap=cfg.CHUNK_OVERLAP,
        encoding_name=cfg.TIKTOKEN_ENCODING,
    )
    console.print(
        f"[cyan]Embedding sweep target:[/cyan] model={model_768} (768-dim), "
        f"separate index='{index_768}', namespace='{ns_768}', {len(chunks)} vectors"
    )
    if not allow_pinecone_writes:
        raise RuntimeError(
            "Dry preview only. Re-run with --allow-pinecone-writes to create/upsert index 'verirag-768'."
        )

    pc = Pinecone(api_key=cfg.PINECONE_API_KEY)
    index = ensure_pinecone_index(
        pc=pc,
        index_name=index_768,
        dimension=768,
        cloud=cfg.PINECONE_CLOUD,
        region=cfg.PINECONE_REGION,
    )
    vecs = embed_documents([c.text for c in chunks], model_name=model_768, batch_size=cfg.EMBEDDING_BATCH_SIZE)
    clear_namespace(index, namespace=ns_768)
    upsert_chunks(index=index, chunks=chunks, embeddings=vecs, namespace=ns_768, batch_size=cfg.PINECONE_UPSERT_BATCH_SIZE)

    cfg_768 = cfg.model_copy(update={"EMBEDDING_MODEL": model_768, "PINECONE_INDEX": index_768, "PINECONE_NAMESPACE": ns_768})
    book_rows = load_eval_dataset(split="all", category="book")
    res = evaluate_retrieval_mode(book_rows, mode="hybrid_rerank", namespace=ns_768, settings=cfg_768)
    res["mode"] = f"bge-base ({index_768})"
    return res


def main() -> int:
    """CLI entry point for retrieval-only experiments."""
    parser = argparse.ArgumentParser(description="Retrieval-only experiments (no generation/judge calls)")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["vector", "hybrid", "hybrid_rerank"],
        choices=["vector", "hybrid", "hybrid_rerank"],
    )
    parser.add_argument("--sweep-chunks", type=str, default=None, help="Comma-separated chunk sizes, e.g. 300,600,900")
    parser.add_argument("--sweep-embeddings", action="store_true", help="Compare BGE-base in separate index verirag-768")
    parser.add_argument("--allow-pinecone-writes", action="store_true", help="Required for optional sweeps")
    args = parser.parse_args()

    book_rows = load_eval_dataset(split="all", category="book")
    results: list[dict[str, Any]] = []
    for mode in args.modes:
        results.append(evaluate_retrieval_mode(book_rows, mode=mode))

    if args.sweep_chunks:
        sizes = [int(x.strip()) for x in args.sweep_chunks.split(",") if x.strip()]
        results.extend(run_chunk_size_sweep(sizes, allow_pinecone_writes=args.allow_pinecone_writes))

    if args.sweep_embeddings:
        results.append(run_embedding_sweep(allow_pinecone_writes=args.allow_pinecone_writes))

    tbl = Table(title="VeriRAG Retrieval-Only Results (all kept book questions)")
    tbl.add_column("Mode", style="bold")
    tbl.add_column("n", justify="right")
    tbl.add_column("Hit@5 (95% CI)")
    tbl.add_column("MRR (95% CI)")
    tbl.add_column("Avg First Gold Rank")
    for r in results:
        rank_str = f"{r['avg_gold_rank']:.2f} (hits={r['gold_hits']})" if r["avg_gold_rank"] is not None else "—"
        tbl.add_row(
            r["mode"],
            str(r["n"]),
            _fmt_rate_ci(r["hit_at_5"], r["hit_ci"], r["n"]),
            _fmt_rate_ci(r["mrr"], r["mrr_ci"], r["n"]),
            rank_str,
        )
    console.print(tbl)
    console.print(
        "[yellow]Note: Using all 20 book questions (dev+test) to choose RETRIEVAL_MODE means test-split "
        "retrieval hit rates are optimistic; end-to-end answer metrics are not tuned on test.[/yellow]"
    )
    write_retrieval_markdown(results)
    console.print(f"[green]Saved:[/green] {RETRIEVAL_MD_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
