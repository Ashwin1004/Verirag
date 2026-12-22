# Resume Bullets & Verified Claim Map

> **IMPORTANT (Addendum Rule 5)**: Metric placeholders marked `[PENDING RUN]` must be replaced **only** with observed numbers from saved result files after completing Testing Phases `D`, `P6-test`, `R1-test`, `L1`, `P10-test`, and `G1-test`.

## Project Bullets (Verified Implementation Claims)
- Engineered **VeriRAG**, a self-correcting Agentic RAG system in **LangGraph**, **FastAPI** (SSE token/trace streaming), and **React + TypeScript + Tailwind**, combining **BAAI/bge-small-en-v1.5** (Pinecone cosine) + **rank_bm25** via **Reciprocal Rank Fusion** and **Cohere Rerank v3.5**.
- Built an end-to-end **multi-provider quota & reliability layer** across **Groq** and **Google Gemini** (`tenacity` Retry-After backoff, diskcache, persisted per-model RPM/TPM/RPD rate limiters with Pacific-midnight resets, and resumable `QuotaExhausted` checkpointing).
- Designed a hardened **defense-in-depth `agentic_v2` pipeline** featuring two-tier heuristic prompt-injection guardrails, `<untrusted_source>` delimiter isolation, canary leak blocking & link/HTML sanitization, claim-level faithfulness verification with one-shot regeneration, and deterministic confidence scoring — backed by a 50-attack red-team suite across 7 attack classes (`0` HIGH/MEDIUM false positives on all 40 benchmark questions).
- Constructed a **40-question human-verified evaluation benchmark** (`20` book, `10` web, `10` unanswerable; `12` dev / `28` test) with paired bootstrap confidence intervals, exact McNemar testing, deterministic failure taxonomy, and a leak-safe **distilled cross-encoder grader** pipeline (`training/build_data.py`, `train_grader.py`) that excludes gold +/-1 adjacent pages and held-out test questions.

## Pending Metric Slots (Fill Only From Real Test Outputs)
- `[PENDING RUN — Phase D]`: Baseline vs. Hybrid vs. Graded vs. Agentic test-split correctness, faithfulness, refusal accuracy, and paired bootstrap 95% CIs (`n=28`).
- `[PENDING RUN — Phase P6-test & R1-test]`: `agentic_v2` before/after attack success rate (`50` probes) and Wilson 95% CIs.
- `[PENDING RUN — Phase L1]`: Locust stubbed SSE/sync throughput and p95 latency under concurrency.
- `[PENDING RUN — Phase G1-test]`: Distilled `distilbert-base-uncased` grader vs. LLM grader latency and accuracy on `test` split.
