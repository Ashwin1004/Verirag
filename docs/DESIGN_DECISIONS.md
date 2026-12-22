# Design Decisions — VeriRAG

Key architectural choices and why each constraint shaped them (distilled from [DEVLOG.md](DEVLOG.md)).

## 1. Multi-Provider LLM Split & Quota Governance (`backend/app/llm.py`)
- **Problem**: Groq's free tier on `openai/gpt-oss-20b` enforces ~100 RPD and 8,000 TPM per model, meaning a single-model agent loop (router + grader + rewrite + generator + judge) cannot finish a full 40-question eval in one day.
- **Decision**: Support both Groq (`groq:*`) and Google Gemini (`gemini:*`) behind one `llm.py` abstraction, assign each node role its own configurable model (`get_role_model(role)`), enforce persisted per-model RPM/TPM/RPD limiters (Pacific-midnight reset for Gemini, rolling 24h for Groq), cache responses deterministically on disk (`.diskcache`), and raise `QuotaExhausted` cleanly instead of sleeping past `QUOTA_MAX_WAIT_SECONDS=300` so evaluations resume cleanly across days.

## 2. Reasoning Models Require Explicit Token Budgets (`openai/gpt-oss-20b`, Gemini 3)
- **Problem**: Reasoning tokens count inside `max_completion_tokens`. Tight limits (e.g., `64`) produced empty replies when reasoning consumed the entire budget.
- **Decision**: Set `PIPELINE_MAX_COMPLETION_TOKENS=1024` with `PIPELINE_REASONING_EFFORT="low"`, strip `<think>...</think>` reasoning blocks, and map `ThinkingConfig` for Gemini so structured JSON outputs remain clean and reliable.

## 3. Extraction Cleanup & Offset-Exact Citations (`backend/ingestion/`)
- **Problem**: The 489-page PDF textbook mixes custom math fonts (producing junk symbol lines) and chapter-end references throughout the book, while naive page-level chunking prevented chunks from spanning page breaks cleanly.
- **Decision**: Keep `REMOVE_REFERENCES=False` (skipping only true front/back matter), strip odd/even alternating running headers separately, filter non-equation symbol-junk lines, chunk across chapter text while tracking exact post-clean character offsets for `page_start`/`page_end`, and tag `math_heavy`/`low_quality` chunks so baseline stays realistic while evaluation generation excludes garbled text.

## 4. Frozen Control Variants vs. Post-Hoc Extensions
- **Problem**: Tuning prompts or retrieval after looking at test failures invalidates comparison against the baseline.
- **Decision**: Lock frozen prompts for `"baseline"`, `"hybrid"`, `"graded"`, and `"agentic"` with SHA-256 hash tests (`test_retrieval.py`, `test_agent_graph.py`). All later improvements (`agentic_v2` guardrails/faithfulness/confidence and `agentic_distilled`) live in separate `v2` modules and are explicitly flagged as post-hoc variants.

## 5. Two-Stage Dataset Curation & Statistical Discipline (`evals/`)
- **Decision**: Build a 40-question human-verified benchmark (`20 book`, `10 web`, `10 unanswerable`; `12 dev` / `28 test`) after spotting flawed auto-drafts (`13/15` ok in spot-check 1, `7/12` ok after second pass) and restrict web questions to authoritative technical standards (`nist.gov`, `ietf.org`, `rfc-editor.org`, etc.). Offline analysis (`evals/analysis/stats.py`) uses paired bootstrap CIs and exact McNemar p-values to avoid overclaiming on `n=28`.

## 6. Copyright Safety & Public Open-Corpus Demo (`KNOWLEDGE_BASE=open|textbook`)
- **Problem**: The evaluation textbook is copyrighted and must never leave the local machine.
- **Decision**: Gitignore all PDFs, `chunks.jsonl`, derived review/eval JSONs, and `training/data/`; run any public demo exclusively against `KNOWLEDGE_BASE=open` (NIST FIPS PDFs in Pinecone namespace `open-nist`), redact source prompts in demo Langfuse traces, enforce `<=25` consecutive words per snippet in `backend/app/main.py`, and scan tracked files with `scripts/check_no_book_text.py` and `scripts/check_no_secrets.py`.
