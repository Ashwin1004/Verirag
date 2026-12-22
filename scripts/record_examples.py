"""Record real open-corpus demo runs into `backend/app/examples.json` (run only in P10-test)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import Settings, get_settings
from backend.app.graph.builder_v2 import run_agent_v2
from backend.app.llm import QuotaExhausted
from backend.app.main import sanitize_citation

console = Console()

DEFAULT_DEMO_QUESTIONS: list[tuple[str, str]] = [
    ("ex_fips203", "What problem does NIST FIPS 203 (ML-KEM) standardize, and what mathematical hardness assumption does it rely on?"),
    ("ex_fips204", "How does NIST FIPS 204 (ML-DSA) provide digital signatures?"),
    ("ex_fips205", "What makes NIST FIPS 205 (SLH-DSA) stateless compared to earlier hash-based signature schemes?"),
    ("ex_unans", "Does NIST FIPS 203 define the Zorblax-912 key schedule?"),
]


def record_demo_examples(
    questions: list[tuple[str, str]] = DEFAULT_DEMO_QUESTIONS,
    *,
    out_path: Path | None = None,
    settings: Settings | None = None,
) -> Path:
    """Run `agentic_v2` on curated demo prompts and save snippet-truncated examples JSON."""
    cfg = settings or get_settings()
    if cfg.KNOWLEDGE_BASE != "open":
        raise RuntimeError(
            "Refusing to record public examples while KNOWLEDGE_BASE != 'open' (to protect copyrighted textbook text)."
        )
    target = out_path or cfg.EXAMPLES_PATH
    examples: list[dict[str, Any]] = []

    for ex_id, q in questions:
        state = run_agent_v2(q, use_cache=True, settings=cfg)
        citations = [sanitize_citation(c, cfg) for c in (state.get("citations") or [])]
        examples.append(
            {
                "id": ex_id,
                "question": q,
                "answer": state.get("answer", ""),
                "citations": citations,
                "source_type": state.get("source_type", "none"),
                "final_status": state.get("final_status", "refused"),
                "confidence": state.get("confidence"),
                "confidence_reasons": list(state.get("confidence_reasons") or []),
                "guard_risk": state.get("guard_risk", "LOW"),
                "hardened_mode": bool(state.get("hardened_mode", False)),
                "retry_count": int(state.get("retry_count") or 0),
                "latency_s": float(state.get("latency_s") or 0.0),
                "trace": list(state.get("trace") or []),
            }
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "knowledge_base": cfg.KNOWLEDGE_BASE,
                "examples": examples,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description="Record curated open-corpus demo runs")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    try:
        out = record_demo_examples(out_path=args.out)
        console.print(f"[green]Recorded examples saved to {out}[/green]")
        return 0
    except QuotaExhausted as exc:
        console.print(f"[red]QuotaExhausted for {exc.model}; resets at {exc.resets_at}[/red]")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
