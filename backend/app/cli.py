"""Command-line interface for querying VeriRAG pipelines."""

from __future__ import annotations

import argparse
import logging
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from backend.app.baseline import answer as baseline_answer
from backend.app.baseline import format_citation_label

console = Console()


def _print_result(question: str, mode: str, result: dict[str, Any]) -> None:
    """Render answer, citations, latency, token usage, and cache status with rich."""
    console.print(f"\n[bold cyan]Question:[/bold cyan] {question}  [dim](mode={mode})[/dim]")
    console.print(Panel(Text(str(result.get("answer", ""))), title="Answer", border_style="green"))

    citations = result.get("citations", []) or []
    if citations:
        console.print("[bold]Citations:[/bold]")
        for cit in citations:
            label = format_citation_label(cit)
            snippet = " ".join(str(cit.get("text", "")).split())[:180]
            console.print(f"  {label}\n    [dim]{snippet}...[/dim]")
    else:
        console.print("[yellow]Citations:[/yellow] None cited in answer.")

    cache_label = "[green]HIT[/green]" if result.get("cache_hit") else "[yellow]MISS[/yellow]"
    stats_table = Table(show_header=True, header_style="bold")
    stats_table.add_column("Latency (s)")
    stats_table.add_column("Prompt Tokens")
    stats_table.add_column("Completion Tokens")
    stats_table.add_column("Reasoning Tokens")
    stats_table.add_column("Cache")
    stats_table.add_row(
        f"{float(result.get('latency_s', 0.0)):.3f}",
        str(result.get("prompt_tokens", 0)),
        str(result.get("completion_tokens", 0)),
        str(result.get("reasoning_tokens", 0)),
        cache_label,
    )
    console.print(stats_table)


def main() -> int:
    """Parse CLI arguments and run the requested VeriRAG mode."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("backend").setLevel(logging.INFO)

    parser = argparse.ArgumentParser(description="VeriRAG CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask_parser = subparsers.add_parser("ask", help="Ask a question")
    ask_parser.add_argument("question", type=str, help="Question to answer")
    ask_parser.add_argument(
        "--mode",
        choices=["baseline"],
        default="baseline",
        help="Pipeline mode",
    )
    ask_parser.add_argument("--no-cache", action="store_true", help="Bypass LLM disk cache")

    args = parser.parse_args()
    if args.command == "ask":
        if args.mode == "baseline":
            res = baseline_answer(args.question, use_cache=not args.no_cache)
            _print_result(args.question, args.mode, res)
            return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
