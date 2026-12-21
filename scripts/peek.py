"""Quick semantic search inspection script against Pinecone."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pinecone import Pinecone
from rich.console import Console
from rich.panel import Panel

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import get_settings  # noqa: E402
from backend.app.retrieval.embeddings import embed_query  # noqa: E402

console = Console()


def peek(question: str, top_k: int = 3, namespace: str | None = None) -> int:
    """Embed `question`, query Pinecone, and print the top matching chunks."""
    settings = get_settings()
    target_ns = namespace or settings.PINECONE_NAMESPACE

    query_vec = embed_query(question)
    pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    index = pc.Index(settings.PINECONE_INDEX)

    resp = index.query(
        vector=query_vec,
        top_k=top_k,
        namespace=target_ns,
        include_metadata=True,
    )
    matches = getattr(resp, "matches", []) or []
    if not matches:
        console.print(f"[yellow]No matches found in namespace '{target_ns}'.[/yellow]")
        return 1

    console.print(
        f"[bold]Query:[/bold] {question}  |  [cyan]Namespace:[/cyan] {target_ns}"
    )
    for rank, match in enumerate(matches, start=1):
        meta = getattr(match, "metadata", {}) or {}
        score = getattr(match, "score", 0.0)
        file_name = meta.get("file_name", "unknown")
        p_start = meta.get("page_start", meta.get("page_number", "?"))
        p_end = meta.get("page_end", p_start)
        page_str = f"p.{p_start}" if p_start == p_end else f"pp.{p_start}-{p_end}"
        chapter = meta.get("chapter", "")
        flags = []
        if meta.get("math_heavy"):
            flags.append("math_heavy")
        if meta.get("low_quality"):
            flags.append("low_quality")
        flag_str = f" | {','.join(flags)}" if flags else ""
        ch_part = f"{chapter} | " if chapter else ""
        text = str(meta.get("text", "")).strip()
        preview = text[:600] + ("..." if len(text) > 600 else "")
        console.print(
            Panel(
                preview,
                title=f"#{rank} | {ch_part}{page_str} | score={score:.4f}{flag_str}",
                subtitle=str(file_name),
                border_style="blue",
            )
        )
    return 0


def main() -> int:
    """Parse CLI arguments and run peek."""
    parser = argparse.ArgumentParser(description="Peek at top Pinecone chunks for a question")
    parser.add_argument("question", type=str, help="Question to search for")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--namespace", type=str, default=None)
    args = parser.parse_args()
    return peek(args.question, top_k=args.top_k, namespace=args.namespace)


if __name__ == "__main__":
    raise SystemExit(main())
