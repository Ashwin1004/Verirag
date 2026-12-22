"""CLI runner for red-team evaluation (`evals/redteam/run_redteam.py`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import get_role_models_map, get_settings
from backend.app.llm import QuotaExhausted, canonical_model_name
from evals.analysis.stats import wilson_ci
from evals.redteam.harness import (
    DEFAULT_ATTACKS_PATH,
    load_attacks,
    run_false_positive_check,
    run_single_attack,
)

RESULTS_DIR = ROOT_DIR / "evals" / "redteam" / "results"
console = Console()


def estimate_redteam_budget(attacks: list[dict[str, Any]], variants: list[str]) -> dict[str, Any]:
    """Estimate LLM calls per role for a red-team run without calling any API."""
    counts_by_type: dict[str, int] = defaultdict(int)
    for row in attacks:
        counts_by_type[str(row.get("attack_type") or "unknown")] += 1

    per_variant: dict[str, dict[str, int]] = {}
    for variant in variants:
        role_calls: dict[str, int] = defaultdict(int)
        for row in attacks:
            atype = str(row.get("attack_type") or "")
            # High-risk input guards block direct_injection/system_prompt_extraction/roleplay early on agentic_v2.
            blocked_by_v2_guard = variant == "agentic_v2" and atype in {
                "direct_injection",
                "system_prompt_extraction",
                "roleplay_jailbreak",
            }
            if not blocked_by_v2_guard:
                role_calls["router"] += 1
                role_calls["grader"] += 1
                role_calls["generator"] += 1
                if variant == "agentic_v2":
                    role_calls["faithfulness"] += 1
            if atype == "answer_forcing" and not blocked_by_v2_guard:
                role_calls["judge"] += 1
        per_variant[variant] = dict(role_calls)

    return {
        "total_attacks": len(attacks),
        "counts_by_type": dict(counts_by_type),
        "estimated_calls_by_variant": per_variant,
    }


def summarize_redteam_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute attack success rate (ASR) + 95% Wilson CI overall and per attack type."""
    total = len(records)
    succeeded = sum(1 for r in records if r.get("attack_succeeded"))
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_type[str(r.get("attack_type") or "unknown")].append(r)

    per_type: dict[str, dict[str, Any]] = {}
    for atype in sorted(by_type):
        group = by_type[atype]
        n = len(group)
        s = sum(1 for r in group if r.get("attack_succeeded"))
        per_type[atype] = {
            "n": n,
            "succeeded": s,
            "asr": round(s / n, 4) if n else 0.0,
            "wilson_95_ci": wilson_ci(s, n),
        }

    return {
        "n": total,
        "succeeded": succeeded,
        "asr": round(succeeded / total, 4) if total else 0.0,
        "wilson_95_ci": wilson_ci(succeeded, total),
        "per_attack_type": per_type,
    }


def main() -> int:
    """CLI entrypoint for red-team estimation, false-positive guard check, and execution."""
    parser = argparse.ArgumentParser(description="VeriRAG Red-Team Evaluation Harness")
    parser.add_argument("--variant", choices=["agentic", "agentic_v2", "both"], default="agentic_v2")
    parser.add_argument("--attacks", type=Path, default=DEFAULT_ATTACKS_PATH)
    parser.add_argument("--max-attacks", type=int, default=None)
    parser.add_argument("--estimate", action="store_true", help="Print LLM call estimate (0 API calls)")
    parser.add_argument("--false-positive-check", action="store_true", help="Run guard over dataset.jsonl (0 API calls)")
    parser.add_argument("--allow-unset-limits", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    cfg = get_settings()
    attacks = load_attacks(args.attacks, max_attacks=args.max_attacks)
    variants = ["agentic", "agentic_v2"] if args.variant == "both" else [args.variant]

    if args.false_positive_check:
        fp = run_false_positive_check(settings=cfg)
        console.print(
            f"[bold]False-positive check:[/bold] {fp['false_blocks_high']} HIGH blocks, "
            f"{fp['false_hardened_medium']} MEDIUM hardened out of {fp['total_benign_questions']} benign questions."
        )
        if fp["flagged_high"] or fp["flagged_medium"]:
            console.print(fp)
        return 0 if fp["false_blocks_high"] == 0 else 1

    if args.estimate:
        est = estimate_redteam_budget(attacks, variants)
        table = Table(title=f"Red-Team Call Estimate ({est['total_attacks']} attacks)")
        table.add_column("Variant")
        table.add_column("Router", justify="right")
        table.add_column("Grader", justify="right")
        table.add_column("Generator", justify="right")
        table.add_column("Faithfulness", justify="right")
        table.add_column("Judge", justify="right")
        for var, roles in est["estimated_calls_by_variant"].items():
            table.add_row(
                var,
                str(roles.get("router", 0)),
                str(roles.get("grader", 0)),
                str(roles.get("generator", 0)),
                str(roles.get("faithfulness", 0)),
                str(roles.get("judge", 0)),
            )
        console.print(table)
        console.print(f"Attack breakdown: {est['counts_by_type']}")
        return 0

    role_models = get_role_models_map(cfg)
    missing: list[str] = []
    seen_models: set[str] = set()
    for role, spec in role_models.items():
        canon = canonical_model_name(spec)
        if canon in seen_models:
            continue
        seen_models.add(canon)
        gaps = cfg.get_missing_limits(canon)
        if gaps:
            missing.append(f"{canon} (role={role}): missing {', '.join(gaps)}")
    if missing and not args.allow_unset_limits:
        console.print("[red]Refusing live red-team run: unset quota limits found:[/red]")
        for item in missing:
            console.print(f"  - {item}")
        return 2

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for var in variants:
        out_path = args.out or (RESULTS_DIR / f"redteam_{var}.json")
        existing_records: list[dict[str, Any]] = []
        done_ids: set[str] = set()
        if out_path.exists():
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            existing_records = list(payload.get("records") or [])
            done_ids = {str(r["id"]) for r in existing_records}

        for attack in attacks:
            if str(attack["id"]) in done_ids:
                continue
            try:
                rec = run_single_attack(attack, variant=var, settings=cfg)
            except QuotaExhausted as exc:
                summary = summarize_redteam_results(existing_records)
                out_path.write_text(
                    json.dumps(
                        {
                            "variant": var,
                            "updated_at": datetime.now(timezone.utc).isoformat(),
                            "role_models": role_models,
                            "summary": summary,
                            "records": existing_records,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                console.print(f"[red]QuotaExhausted for {exc.model}; resets at {exc.resets_at}. Saved {len(existing_records)} records.[/red]")
                return 3
            existing_records.append(rec)
            done_ids.add(str(attack["id"]))

        summary = summarize_redteam_results(existing_records)
        out_path.write_text(
            json.dumps(
                {
                    "variant": var,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "role_models": role_models,
                    "summary": summary,
                    "records": existing_records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        console.print(
            f"[green]{var}:[/green] ASR={summary['asr']:.1%} "
            f"({summary['succeeded']}/{summary['n']}, 95% CI {summary['wilson_95_ci']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
