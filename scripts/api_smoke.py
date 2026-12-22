"""Smoke script for FastAPI endpoints (`--local-stub` runs offline via TestClient)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import httpx

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import Settings
from backend.app.main import create_app


def _stub_stream(question: str, **_kwargs: Any):
    yield {"guardrail": {"guard_risk": "LOW", "trace": [{"node": "guardrail", "decision": "LOW"}]}}
    yield {
        "postprocess": {
            "answer": f"Stubbed response for: {question} [1]",
            "final_status": "answered_docs",
            "source_type": "documents",
            "confidence": "high",
            "confidence_reasons": ["Stub smoke mode"],
            "citations": [
                {
                    "n": 1,
                    "source_type": "documents",
                    "chapter": "Stub Chapter",
                    "page_start": 1,
                    "page_end": 1,
                    "text": "One two three four five six seven eight nine ten.",
                }
            ],
            "trace": [
                {"node": "guardrail", "decision": "LOW"},
                {"node": "postprocess", "decision": "answered_docs"},
            ],
        }
    }


def _stub_run(question: str, **_kwargs: Any) -> dict[str, Any]:
    return {
        "answer": f"Stubbed sync response for: {question} [1]",
        "final_status": "answered_docs",
        "source_type": "documents",
        "confidence": "high",
        "confidence_reasons": ["Stub smoke mode"],
        "citations": [
            {
                "n": 1,
                "source_type": "documents",
                "chapter": "Stub Chapter",
                "page_start": 1,
                "page_end": 1,
                "text": "Stub snippet.",
            }
        ],
        "trace": [{"node": "guardrail", "decision": "LOW"}],
        "latency_s": 0.01,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="VeriRAG FastAPI smoke check")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--local-stub", action="store_true", help="Run offline via FastAPI TestClient with stubs")
    parser.add_argument("--question", default="What is Shannon entropy?")
    args = parser.parse_args()

    if args.local_stub:
        from fastapi.testclient import TestClient

        app = create_app(
            settings=Settings(KNOWLEDGE_BASE="open", LLM_STUB=True),
            run_fn=_stub_run,
            stream_fn=_stub_stream,
        )
        client = TestClient(app)
        for path in ("/api/health", "/api/info", "/api/examples"):
            r = client.get(path)
            print(path, r.status_code, json.dumps(r.json())[:140])
        r_sync = client.post("/api/ask/sync", json={"question": args.question})
        print("/api/ask/sync", r_sync.status_code, r_sync.json()["final_status"])
        with client.stream("POST", "/api/ask", json={"question": args.question}) as r_sse:
            lines = [line for line in r_sse.iter_lines() if line]
            print("/api/ask SSE frames:", len(lines))
        return 0

    with httpx.Client(base_url=args.base_url, timeout=60.0) as client:
        for path in ("/api/health", "/api/info", "/api/examples"):
            r = client.get(path)
            r.raise_for_status()
            print(path, r.status_code, json.dumps(r.json())[:140])
        r_sync = client.post("/api/ask/sync", json={"question": args.question})
        r_sync.raise_for_status()
        print("/api/ask/sync", r_sync.status_code, r_sync.json()["final_status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
