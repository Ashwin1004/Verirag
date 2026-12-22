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
from backend.app.llm import list_quota_statuses
from backend.app.retrieval.rerank import get_cohere_call_counts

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


def _print_quota_table(*, allow_unset_limits: bool = False) -> int:
    """Render per-model daily quota usage and refuse if active limits are unset."""
    statuses = list_quota_statuses()
    tbl = Table(title="VeriRAG Per-Model Quota Status")
    tbl.add_column("Model", style="bold", no_wrap=True)
    tbl.add_column("Roles")
    tbl.add_column("Used", justify="right")
    tbl.add_column("RPD", justify="right")
    tbl.add_column("Rem", justify="right")
    tbl.add_column("RPM / TPM / Out-TPM")
    tbl.add_column("Reset Policy")
    tbl.add_column("Missing")

    missing_active: list[tuple[str, list[str]]] = []
    for st in statuses:
        rpd = st["rpd_limit"]
        rpd_str = str(rpd) if rpd > 0 else "unset"
        rem_str = str(st["remaining_today"]) if st["remaining_today"] is not None else "unset"
        rpm_str = str(st["rpm_limit"]) if st["rpm_limit"] > 0 else "unset"
        tpm_str = str(st["tpm_limit"]) if st["tpm_limit"] > 0 else "unset"
        out_str = str(st["output_tpm_limit"]) if st["output_tpm_limit"] > 0 else "unset"
        missing = list(st.get("missing_limits") or [])
        if missing and st.get("role", "tracked") != "tracked":
            missing_active.append((st["model"], missing))
        tbl.add_row(
            st["model"],
            st.get("role", ""),
            str(st["used_today"]),
            rpd_str,
            rem_str,
            f"{rpm_str} / {tpm_str} / {out_str}",
            st["reset_policy"],
            ", ".join(missing) if missing else "[green]none[/green]",
        )
    console.print(tbl)

    co_counts = get_cohere_call_counts()
    console.print(
        f"[cyan]Cohere Rerank calls ({co_counts['month']}):[/cyan] "
        f"{co_counts['month_calls']} this month / {co_counts['total_calls']} total"
    )

    if missing_active and not allow_unset_limits:
        for mod, miss in missing_active:
            console.print(
                f"[bold red]Missing required limits for {mod}: {', '.join(miss)} (currently 0/unset). "
                f"Refusing real calls until configured in backend/app/config.py or .env "
                f"(pass --allow-unset-limits for emergencies only).[/bold red]"
            )
        return 1
    return 0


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

    quota_parser = subparsers.add_parser(
        "quota", help="Show requests used and remaining today per model"
    )
    quota_parser.add_argument(
        "--allow-unset-limits",
        action="store_true",
        help="Allow exit 0 even when required limits are 0 (unset)",
    )

    args = parser.parse_args()
    if args.command == "ask":
        if args.mode == "baseline":
            res = baseline_answer(args.question, use_cache=not args.no_cache)
            _print_result(args.question, args.mode, res)
            return 0
    if args.command == "quota":
        return _print_quota_table(allow_unset_limits=bool(args.allow_unset_limits))

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
