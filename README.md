# VeriRAG — Self-Correcting Agentic RAG Assistant

VeriRAG is an end-to-end Agentic Retrieval-Augmented Generation system built with **LangGraph**, **FastAPI** (SSE streaming), **React + Vite + Tailwind**, **Pinecone** + **rank_bm25** hybrid retrieval, **Cohere Rerank**, **Tavily** web fallback, **Langfuse** tracing, and a **quota-aware Groq + Gemini** client layer.

## Architecture

```mermaid
flowchart LR
    U[User Question] --> G[Guardrail HIGH/MED/LOW]
    G -->|HIGH risk| PP[Postprocess & Safe Block]
    G -->|LOW / MED| R[Router]
    R -->|direct| DA[Direct Answer]
    R -->|web| WS[Tavily Web Search]
    R -->|documents| RET[Hybrid Vector + BM25 + Cohere Rerank]
    RET --> GR[Grader LLM or Distilled]
    WS --> GR
    GR -->|sufficient / false_premise| GEN[Generate with Citations]
    GR -->|insufficient & retries < max| RW[Query Rewrite]
    RW --> RET
    GR -->|exhausted & web enabled| WS
    GR -->|exhausted & no web| REF[Fallback Refusal]
    GEN --> FC[Faithfulness Check & 1x Regen]
    FC --> PP
    DA --> PP
    REF --> PP
```

## Key Implemented Capabilities
- **Hybrid Retrieval & Reranking (`backend/app/retrieval/`)**: Dense vector search (`BAAI/bge-small-en-v1.5` via `fastembed` in Pinecone) + disk-persisted `rank_bm25` fused via Reciprocal Rank Fusion (`k=60`) and hosted `rerank-v3.5` (with cache, `COHERE_RPM` limiter, and automatic fallback).
- **Multi-Provider LLM & Quota Governance (`backend/app/llm.py`)**: Per-role models (`router`, `grader`, `rewrite`, `generator`, `faithfulness`, `guard`, `judge`) across Groq and Gemini with deterministic `.diskcache` memoization, `tenacity` Retry-After exponential backoff, persisted daily/minute rate limiters, and resumable `QuotaExhausted` stops.
- **Defense-in-Depth (`agentic_v2` & `evals/redteam/`)**: Two-tier heuristic input guard (`0/40` false positives on `evals/dataset.jsonl`), `<untrusted_source>` delimiting, canary leak detection, markdown/HTML sanitizer, claim-level faithfulness verifier (1x regeneration / refusal fallback), deterministic confidence indicator ([docs/CONFIDENCE.md](docs/CONFIDENCE.md)), and 50-attack red-team harness across 7 categories.
- **Streaming Web App (`backend/app/main.py`, `frontend/`)**: FastAPI SSE endpoint (`POST /api/ask`) streaming live LangGraph node traces, per-IP sliding-window throttling, daily cap protection, `<=25`-word snippet truncation in open-corpus demo mode (`KNOWLEDGE_BASE=open`), and a dependency-light React + TypeScript + Tailwind UI ([docs/FRONTEND.md](docs/FRONTEND.md)).
- **Distilled Local Grader (`training/`, `backend/app/graph/distilled_grader.py`)**: Leak-safe dev-only pair builder (excluding +/-1 pages around gold passages) and HuggingFace classifier trainer with `GRADER_BACKEND=llm|distilled` (`agentic_distilled`).

## Evaluation Dataset & Status
- **Benchmark Set (`evals/dataset.jsonl`, gitignored)**: `40` human-verified questions (`20` book, `10` web from authoritative standards such as NIST/IETF/RFC, `10` unanswerable), split deterministically into `12 dev` and `28 test` (`14` book, `7` web, `7` unanswerable).
- **Curation Record (`evals/review_meta.json`)**: Auto-triage spot check 1 passed `13/15` book (`book_019`, `book_059` dropped) and `10/10` unanswerable; second human pass on the remaining `12` book items settled at `7` ok / `5` dropped after re-checking `book_013` & `book_058`.
- **Known Limitations**: Small test split (`n=28`), zero questions from Chapter 8, few from Chapters 1, 4, and 9, and retrieval mode selection used all kept book questions (so retrieval hit-rate on test is slightly optimistic; answer metrics remain un-tuned on test).

| Evaluation Suite | Status | Artifacts / Command |
| --- | --- | --- |
| Retrieval comparison (`hit@5`, `MRR`) | **Not run yet** (Phase D pending) | `python evals/retrieval_experiments.py` |
| End-to-end eval (`baseline`, `hybrid`, `graded`, `agentic`) | **Not run yet** (Phase D pending; only early 5-q smoke exists in `evals/results/summary.md`) | `python evals/run_eval.py --variant <name> --split test` |
| Paired stats, McNemar, charts (`docs/RESULTS.md`) | **Not run yet** (Phase S1 pending) | `python -m evals.analysis.report` |
| Guardrails eval (`agentic_v2` & ablations) | **Not run yet** (Phase P6-test pending) | `python evals/run_eval.py --variant agentic_v2 --split test` |
| Red-team suite (`50` probes, 7 classes) | **Not run yet** (Phase R1-test pending) | `python evals/redteam/run_redteam.py --variant both` (`--false-positive-check`: `0/40` HIGH/MED) |
| Stub load test (`Locust`) | **Not run yet** (Phase L1 pending) | `locust -f locustfile.py --headless -u 10 -r 2 -t 30s` |
| Distilled grader training & eval | **Not run yet** (Phase G1-test pending) | `training/COLAB_INSTRUCTIONS.md` & [docs/MODEL_CARD.md](docs/MODEL_CARD.md) |

## Quick Start (PowerShell)

```powershell
# 1. Backend tests & lint (zero API quota)
.\.venv\Scripts\python.exe -m pytest --timeout=60 -x -q
.\.venv\Scripts\ruff.exe check backend evals scripts training
.\.venv\Scripts\python.exe scripts/check_no_secrets.py
.\.venv\Scripts\python.exe scripts/check_no_book_text.py

# 2. Local backend in zero-quota stub mode
$env:LLM_STUB='1'
.\.venv\Scripts\uvicorn.exe backend.app.main:app --reload --port 8000

# 3. Frontend (separate terminal)
cd frontend
npm install
npm run dev
```

See [docs/DEPLOY.md](docs/DEPLOY.md), [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md), [docs/CONFIDENCE.md](docs/CONFIDENCE.md), and [docs/DEVLOG.md](docs/DEVLOG.md) for architecture and deployment details.
