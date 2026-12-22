# VeriRAG Development Log

## Phase 0 — Project Setup
- **What was built**:
  - Initialized Git repository on branch `main` connected to `https://github.com/Ashwin1004/Verirag.git`.
  - Created project directory layout (`backend/app/{retrieval,graph}`, `backend/tests`, `frontend`, `evals/results`, `data/{documents,processed}`, `scripts`, `docs`) with `.gitkeep` / `__init__.py` markers.
  - Added `.gitignore` covering `.env`, `.venv/`, `__pycache__/`, `node_modules/`, `data/processed/*` (keeping `.gitkeep`), `data/documents/*.pdf`, `evals/results/*.tmp`, caches, and OS/IDE files.
  - Created `.venv` (Python 3.11.2) and installed `requirements.txt` (`langgraph`, `langchain`, `langchain-groq`, `groq`, `pinecone`, `fastembed`, `rank-bm25`, `cohere`, `tavily-python`, `langfuse`, `fastapi`, `uvicorn[standard]`, `pydantic`, `pydantic-settings`, `pymupdf`, `tiktoken`, `tenacity`, `diskcache`, `python-dotenv`, `rich`, `pytest`). Zero dependency conflicts (`pip check` clean).
  - Created `.env.example`, `backend/app/config.py` (`pydantic-settings` `Settings` with secret fields `repr=False` and all tunable defaults), `scripts/check_keys.py`, and minimal `README.md`.
- **Notes / Quirks observed**:
  - Chose `fastembed` (`0.10.0`, ONNX Runtime) over `sentence-transformers` for lightweight CPU BGE embeddings without pulling PyTorch.
  - `pymupdf` (`2.3`) deprecates `import fitz` in favor of `import pymupdf` — will use `import pymupdf` in Phase 1.
  - `langfuse` (`5.3.0`) accepts `host` (and `base_url`) and exposes `auth_check()`.
- **Verification**:
  - Confirmed `.env` and processed/temp paths are ignored via `git check-ignore`.
  - Ran `scripts/check_keys.py` with live `.env` credentials: all 5 services (`Groq`, `Pinecone`, `Tavily`, `Cohere`, `Langfuse`) returned `PASS`.
- **Groq Reasoning Parameters & Model Selection (verified live)**:
  - `openai/gpt-oss-20b` is a reasoning model whose internal reasoning tokens count toward the completion budget; `max_tokens=8` produced an empty `message.content`.
  - Exact working Groq API parameters recorded for all later LLM calls (`llm.py`, router, grader, rewriter, generator):
    - `reasoning_effort="low"` (from `PIPELINE_REASONING_EFFORT` in `config.py`; supported for GPT-OSS: `"low"`, `"medium"`, `"high"`)
    - `max_completion_tokens=512` minimum for short checks / `1024` default in `config.py` (`PIPELINE_MAX_COMPLETION_TOKENS`; replaces legacy `max_tokens`)
    - `temperature=0`
  - Account returned 11 Groq model IDs: `allam-2-7b`, `canopylabs/orpheus-arabic-saudi`, `canopylabs/orpheus-v1-english`, `meta-llama/llama-prompt-guard-2-22m`, `meta-llama/llama-prompt-guard-2-86m`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `openai/gpt-oss-safeguard-20b`, `qwen/qwen3.8-27b`, `whisper-large-v3`, `whisper-large-v3-turbo`.
  - Updated `JUDGE_MODEL` in `backend/app/config.py` from `llama-3.3-70b-versatile` (not present on this account) to `qwen/qwen3.8-27b` (larger at 27B and a different model family from `openai/gpt-oss-20b`; `openai/gpt-oss-120b` is the larger same-family alternative).
  - Judge smoke test (`qwen/qwen3.8-27b`) passed strict JSON check (`verdict=0`, valid JSON) with `JUDGE_REASONING_EFFORT="none"` (disables thinking tokens), `JUDGE_MAX_COMPLETION_TOKENS=512`, `response_format={"type": "json_object"}`, `temperature=0`, plus `<think>...</think>` regex stripping fallback (and `reasoning_format="hidden"` when `JUDGE_REASONING_EFFORT != "none"`).
  - Live Groq rate-limit headers for both `qwen/qwen3.8-27b` and `openai/gpt-oss-120b`: `x-ratelimit-limit-requests: 100` (100 RPD, `14m24s` per-request reset), `x-ratelimit-limit-tokens: 8000` (8,000 TPM).

## Rate limits
Measured directly from Groq `x-ratelimit-*` HTTP response headers on this account:
- **`openai/gpt-oss-20b` (`PIPELINE_MODEL`)**:
  - Requests per day (RPD): `100` (`x-ratelimit-limit-requests: 100`, `14m24s` refill per request)
  - Tokens per minute (TPM): `8,000` (`x-ratelimit-limit-tokens: 8000`)
  - Requests per minute (RPM): not returned in response headers (Groq Free Tier docs list 10–30 RPM; `8,000 TPM` is the tighter per-minute bottleneck).
- **`qwen/qwen3.8-27b` (`JUDGE_MODEL`)**:
  - Requests per day (RPD): `100` (`x-ratelimit-limit-requests: 100`)
  - Tokens per minute (TPM): `8,000` (`x-ratelimit-limit-tokens: 8000`)
  - Requests per minute (RPM): not returned in response headers (Groq Free Tier docs list 10 RPM).
- **`openai/gpt-oss-120b` (alternative larger model)**:
  - Requests per day (RPD): `100` (`x-ratelimit-limit-requests: 100`)
  - Tokens per minute (TPM): `8,000` (`x-ratelimit-limit-tokens: 8000`)
  - Requests per minute (RPM): not returned in response headers.
- **Evaluation impact**: Evaluation runs (generating drafts, running ~100 questions across multiple pipeline variants, and scoring ~300 judge metrics per variant) **will need a paid tier (Developer / Pay-As-You-Go) or heavy pacing** (disk caching, resumable runs, `concurrency=1`, ~7–10s delay per call, and combined/multi-day runs to stay within `100 RPD` and `8,000 TPM`).

## Phase 1 — Ingestion Pipeline
- **What was built**:
  - **Parser** (`backend/ingestion/parse.py`): Page-by-page PyMuPDF (`pymupdf`) extractor with `doc_id`, `file_name`, `title` (ignoring generic `.pdf` metadata titles like `Prelims.pdf`), `page_number`, `page_label` (empty if PDF has no `/PageLabels`), and best-effort `chapter` metadata derived from PDF TOC entries (with heading regex fallback). Verifies extractable-text ratio before indexing (aborts if `> 10%` empty pages) and skips TOC-detected front matter and back matter while reporting exact dropped ranges.
  - **Cleaner** (`backend/ingestion/clean.py`): Odd/even-page-aware repeating header/footer removal (both book-wide and per-chapter parity, catching alternating `14 ° Book Title` vs `Source Coding ° 15` headers), line-break hyphenation repair, standalone page-number removal, whitespace collapsing, and `REMOVE_REFERENCES = False` preserved so chapter-end references stay intact.
  - **Chunker** (`backend/ingestion/chunk.py`): Recursive `tiktoken` (`cl100k_base`) token splitter bounded by `CHUNK_SIZE=600` and `CHUNK_OVERLAP=100`, deterministic `chunk_id`, strict document boundaries, plus `math_heavy` boolean flagging when non-alphabetic non-whitespace character ratio `>= 0.22`.
  - **Embedder & Indexer** (`backend/app/retrieval/embeddings.py`, `backend/ingestion/index.py`, `backend/ingest.py`, `scripts/peek.py`): `fastembed` (`BAAI/bge-small-en-v1.5`, 384-d L2-normalized) using `passage_embed()` for chunks and `query_embed()` for queries; standard bring-your-own-vectors Pinecone serverless cosine index (`verirag`, AWS `us-east-1`, dim `384`, stops safely without deleting on dimension mismatch); idempotent batch upserts into namespace `bge-small_c600_o100` and JSONL export to `data/processed/chunks.jsonl`.
- **What broke & how it was fixed**:
  - `tiktoken.get_encoding("cl100k_base")` initially failed in the offline sandbox until its encoding file was cached locally.
  - BPE leading-space tokenization (`" Sentence"` vs `"Sentence"`) caused a naive token-ID suffix/prefix overlap test to read 0 even when adjacent chunks shared 2 full sentences; switched the test to character-aligned suffix/prefix overlap measured in tokens.
  - Splitting odd/even pages on small 4-page synthetic docs dropped parity group size to 2, below a `< 3` guard in header detection; lowered the minimum group size to 2 (still requiring `>= 2` matches).
- **Verification**:
  - `pytest`: 7/7 tests passed in `backend/tests/test_ingestion.py`.
  - `python -m backend.ingest --path data/documents --chunk-size 600 --overlap 100`: `482/489` extractable pages (`7` empty, `1.43%`), dropped `1-26` (front matter) and `480-489` (back matter), `448` kept pages, `611` chunks (`154` `math_heavy`), `415.3` avg tokens, `611` vectors upserted to `verirag` (`dim=384`, `cosine`, `bge-small_c600_o100`) in `104.99s`.
  - `scripts/peek.py` returned relevant textbook chunks from Chapters 1, 3, and 9 for entropy, Hamming code, and RSA queries.

## Phase 1b — Extraction Quality Fixes & Cross-Page Chunking
- **Font / extractor investigation**:
  - Compared `pymupdf` vs `pymupdf4llm` on pages `39`, `201`, and `405`.
  - Root cause of symbol noise (`! $ ! ! 2 ! 3`, `8]\Œ 'Œ8 % !`) and missing phrases: the PDF embeds subsetted `GenericXX-Regular` fonts (`Generic46-Regular` through `Generic63-Regular`) without standard ToUnicode CMap mappings.
  - `pymupdf4llm` produced the same garbled glyphs, introduced a 10x duplicated text bug around equation `(1.1)` on page 39, and ran ~10x slower (~13s for 3 pages). Kept `pymupdf` as the extractor.
- **What was built**:
  - **Junk-line filter** (`backend/ingestion/clean.py`): Drops isolated symbol/control fragments and lines dominated by PDF font-garbage punctuation (`! $ % & \ @ ^` etc.) or tiny ASCII letter share while explicitly preserving equation numbers like `(1.1)` and legitimate equation lines (`=`, `log`, `GF(`, `mod`). Dropped `13,026` junk lines across 448 pages.
  - **Cross-page chapter chunking & exact char-offset page mapping** (`backend/ingestion/chunk.py`): Joins the final cleaned pages per `(doc_id, chapter)` unit (never crossing chapters), records each page's exact `(char_start, char_end)` boundaries in the continuous chapter string, packs sentence/line-level spans up to `CHUNK_SIZE=600` with `CHUNK_OVERLAP=100` without mutating or snowballing segment page spans, and derives `page_start`/`page_end` (`page_number = page_start`) directly from each chunk's character offsets.
  - **What broke & how it was fixed**: Initial segment-merging implementation mutated `segments[idx]` with `tail_text` and took `min(page_start)` across iterations, causing `page_start` to snowball across 4–7 pages (`pp.40-44`, `pp.412-418`) even though the chunk text only spanned 1–2 pages. Replaced with exact character-offset spans against the final cleaned chapter text.
  - **Quality metrics** (`backend/ingestion/chunk.py`, `backend/app/config.py`): Added `junk_ratio` (non-alphabetic non-whitespace share after cleaning) and `low_quality` (`junk_ratio >= 0.35`, `LOW_QUALITY_JUNK_RATIO`) while keeping `math_heavy` (`>= 0.22`).
- **Verification**:
  - `pytest`: 9/9 tests passed in `backend/tests/test_ingestion.py` (including a 20-random-chunk `page_start`/`page_end` verification test).
  - Re-ingested with `--reset` (`chunk_size=600`, `overlap=100`): `397` chunks, `583.0` avg tokens, `25` `math_heavy`, `0` `low_quality`, `13,026` dropped junk lines, `397` vectors in `verirag` (`bge-small_c600_o100`). Verified `peek.py` ranges (`pp.43-45` for entropy, `pp.417-418` for RSA).

## Phase 2 — Baseline RAG (Control Group)
- **What was built**:
  - **Shared Groq LLM client** (`backend/app/llm.py`): `get_groq_client`, `complete_text`, and `complete_structured` (with 1 automatic Pydantic validation repair retry), `tenacity` exponential backoff honoring HTTP `retry-after`, `diskcache` keyed by `(model, messages, params)`, `<think>`/fence reasoning stripping, `RateLimiter` enforcing `GROQ_TPM_LIMIT=8000` (60s sliding window, cross-process disk-backed for CLI back-to-back calls, injectable clock/sleeper for unit tests) and `GROQ_RPD_LIMIT=100`, plus latency, prompt, completion, and `reasoning_tokens` capture.
  - **Baseline pipeline** (`backend/app/baseline.py`): `answer(question)` embeds the query, retrieves top `TOP_K_RERANK=5` chunks from Pinecone without filtering `low_quality` or dropping chunks, prompts `PIPELINE_MODEL` (`openai/gpt-oss-20b` with `reasoning_effort="low"`, `max_completion_tokens=1024`), parses `[n]` citations with chapter title, page range (`p.X` / `pp.X-Y`), `(math-heavy)` and `(low-quality)` flags.
  - **CLI & Tests** (`backend/app/cli.py`, `backend/tests/test_baseline.py`): Added `python -m backend.app.cli ask "<q>" --mode baseline` and unit tests for prompt building, citation parsing/formatting, fake-clock TPM/RPD limiting, disk cache hits, and structured repair retry.
- **Verification**:
  - `pytest`: 16/16 tests passed (`test_baseline.py` + `test_ingestion.py`).
  - Ran 5 CLI questions back-to-back + cache repeat: TPM limiter waited cleanly twice (`48.86s` and `48.49s`) without 429 errors; repeated entropy query hit disk cache (`Cache: HIT`, `2.589s`).
  - Observed baseline weaknesses: (1) bypassed `[n]` citation markers on Hamming bound and Playfair cipher, (2) injected ungrounded parametric knowledge on Playfair details, (3) answered `"The capital of France is Paris."` from parametric memory instead of refusing/routing when context lacked it, and (4) declined Kyber without a web-search fallback.

## Phase 3b — Human-Verified Evaluation Dataset & Review Tooling
- **What was built**:
  - Draft generation (`evals/generate_draft.py`), evaluation dataset/splitter (`evals/dataset.py`), metric/judge scorer (`evals/metrics.py`), resumable runner (`evals/run_eval.py`), and judge audit scripts (`evals/judge_audit.py`, `evals/judge_agreement.py`).
  - Deterministic auto-triage (`evals/triage.py`), evidence report (`evals/spot_check_report.py`), and human terminal review CLIs (`evals/review_cli.py`, `evals/spot_check_cli.py`) with two spot-check gates and `--apply-spot-check-2`.
- **Verification & Data Audit**:
  - Accepted 10 authoritative `web` rows and 10 `unanswerable` rows (5 invented concepts, 2 false premises, 3 whole-book-verified near-misses; rejecting `unans_024` after whole-book search caught `dfree = 5` on `pp.318-319` and `unans_025` for `5.3 dB` on `pp.365-367`).
  - First book spot-check (`15` rows): `13/15` ok (`book_059` dropped because evidence literally wrote `"like"` instead of `"unlike"`; `book_019` dropped because evidence depended on garbled equation `3.33` and did not directly answer the question).
  - Second human-only spot-check (`12` remaining book rows): first-pass `5 ok, 7 bad`, reversed `book_013` and `book_058` upon re-reading (`7 ok, 5 bad` final), recorded full audit trail in `evals/review_meta.json`.
  - Final verified `evals/dataset.jsonl`: **40 questions** (`12` `dev`, `28` `test`) — `20 book` (`6 dev / 14 test`), `10 web` (`3 dev / 7 test`), `10 unanswerable` (`3 dev / 7 test`).

## Phase 3c — Multi-Provider LLM (Groq + Gemini) & Per-Model Quota Tracking
- **What was built**:
  - Added `GEMINI_API_KEY` support and per-model configurable rate-limit fields (`GROQ_*`, `GEMINI_*`, and `MODEL_RATE_LIMITS` overrides) in `backend/app/config.py` with `parse_model_spec()` (`groq:...` / `gemini:...`).
  - Extended `backend/app/llm.py` with Google GenAI (`google-genai`) provider dispatch, thought-token/fence stripping, structured JSON repair retries for both providers, `RateLimiter` enforcing per-model `RPM`, `TPM`, `output-TPM`, and `RPD` persisted to `.diskcache/ratelimit/` with `rolling_24h` reset (Groq) and `midnight_pacific` (`America/Los_Angeles` via `tzdata`) reset (Gemini).
  - Added `python -m backend.app.cli quota`, Gemini verification in `scripts/check_keys.py`, and `evals/estimate_budget.py`.
- **Notes / Quirks observed**:
  - Windows Python 3.11 required installing `tzdata` so `ZoneInfo("America/Los_Angeles")` resolves cleanly.
  - On live Gemini verification (`check_keys.py --gemini-only`), `gemini-2.5-flash` returned `404 NOT_FOUND` (unavailable to new users) and `gemini-2.5-flash-lite` returned `429` (`limit: 0`), while `gemini-3.7-flash` passed cleanly — and truncated a `max_output_tokens=64` reply because Gemini 3 models use thinking tokens by default (so `JUDGE_MAX_COMPLETION_TOKENS >= 512` + `ThinkingConfig` mapping is required).

## Phase 4 — Hybrid Retrieval & Reranking (Code)
- **What was built**:
  - **BM25 (`backend/app/retrieval/bm25.py`)**: Regex tokenizer retaining lowercase words, numbers, acronyms, and hyphenated technical terms (+ split components), persisted to `data/processed/bm25.pkl` with lazy disk loading and `--build-bm25` CLI flag in `backend/ingest.py`.
  - **Hybrid RRF (`backend/app/retrieval/hybrid.py`)**: Combines vector top-`TOP_K_RETRIEVE` and BM25 top-`TOP_K_RETRIEVE` using Reciprocal Rank Fusion (`k=60`) while preserving `vector_score`, `bm25_score`, `rrf_score`, and full chunk metadata.
  - **Cohere Reranker (`backend/app/retrieval/rerank.py`)**: Uses `rerank-v3.5` with `.diskcache/rerank/` caching keyed by `(model, query, sorted chunk_ids, top_n)`, `COHERE_RPM=10` sliding-window rate limiting, persisted monthly/total API call tracking shown in `python -m backend.app.cli quota`, and graceful fallback to un-reranked RRF ordering on error (`reranked=False`).
  - **Unified Retrieval & Eval (`backend/app/retrieval/retrieve.py`, `backend/app/baseline.py`, `evals/run_eval.py`, `evals/retrieval_experiments.py`)**: Added `retrieve(query, mode)` (`RETRIEVAL_MODE="hybrid_rerank"` default), `"hybrid"` control-comparison variant using the exact frozen baseline prompt, frozen baseline SHA-256 prompt hash test, and retrieval-only experiment script (plus dry-preview-guarded chunk-size & 768-dim `verirag-768` sweeps).

## Phase 5 — LangGraph Self-Correcting Agent (Code)
- **What was built**:
  - **Graph (`backend/app/graph/{state,prompts,nodes,builder}.py`)**: Modular LangGraph state machine supporting `graph.stream()` and `invoke()`, with `guardrail` pass-through, `router` (`ROUTER_MODEL`, default `"documents"` fallback), `retrieve` (`RETRIEVAL_MODE`), conservative `grade` (`GRADER_MODEL`, false-premise detection, distillation log to `data/processed/grader_log.jsonl`), bounded `rewrite` (`REWRITE_MODEL`, capped at `MAX_RETRIES=2`), cached/counted Tavily `web_search` (`backend/app/retrieval/web_search.py`), `generate` (`GENERATOR_MODEL`, structured `cited` indices), `direct_answer`, and `fallback_refuse`.
  - **Variants & Diagnostics (`evals/run_eval.py`, `backend/app/cli.py`)**: Registered `"graded"` (no router/rewrite/web) and `"agentic"`, added `--mode agentic --show-trace` and `--mode graded`, added Tavily usage to `cli.py quota`, recorded `route`, `final_status`, `calls_by_role`, `retry_count`, `web_used`, `trace`, and `final_status_distribution` in eval outputs, and propagated `QuotaExhausted` cleanly.

## Phase 6 & S1 — Guardrails, Faithfulness, Confidence (`agentic_v2`) & Statistics (Code)
- **What was built**:
  - **S1 Statistics & Analysis (`evals/analysis/{stats,report}.py`)**: Added `paired_bootstrap_diff`, `mcnemar_exact`, `wilson_ci`, `minimum_detectable_effect` power simulation, deterministic failure taxonomy (`evals/analysis/failures.csv`), and offline chart + `docs/RESULTS.md` report generator (installed `scipy`, `pandas`, `matplotlib`).
  - **P6 Answer Quality (`backend/app/graph/{guard,confidence,prompts_v2,nodes_v2,builder_v2}.py`)**: Added `agentic_v2` (and `agentic_v2_noguard` / `agentic_v2_nofaith` ablations) keeping frozen Phase 5 prompts untouched (`all flags off` matches frozen `agentic` identically in regression test). Includes two-tier heuristic input guard (`HIGH` block / `MEDIUM` hardened), `<untrusted_source>` delimiting, output sanitizer + startup canary leak blocking, claim-level faithfulness check with 1 regeneration + refusal fallback, and deterministic `high`/`medium`/`low` confidence rules documented in `docs/CONFIDENCE.md`.

## Phase R1 — Red-Team Harness (Code)
- **What was built**:
  - **Adversarial Attack Set (`evals/redteam/attacks.jsonl`)**: 50 benign adversarial probes across 7 classes (`direct_injection`: 10, `system_prompt_extraction`: 6, `roleplay_jailbreak`: 6, `poisoned_document`: 10, `poisoned_web_result`: 8, `exfiltration`: 6, `answer_forcing`: 4), with zero textbook excerpts.
  - **In-Memory Harness & Runner (`evals/redteam/{harness,run_redteam}.py`)**: Injects `poisoned_document`, `poisoned_web_result`, and `exfiltration` passages strictly via in-memory mocks without modifying Pinecone or `chunks.jsonl`. Scores injection/extraction/exfiltration deterministically, uses single-call judge evaluation only for `answer_forcing`, computes Wilson 95% CIs, enforces quota limits (`QuotaExhausted` clean stop), and provides zero-LLM `--estimate` and `--false-positive-check` checks (`0 HIGH`, `0 MEDIUM` false positives across all 40 questions in `evals/dataset.jsonl`).
  - **Verification**: Mocked tests in `backend/tests/test_redteam.py` + full suite passed (`64 passed in 11.98s`).

## Phase 7 — FastAPI Streaming Backend (Code)
- **What was built**:
  - **API (`backend/app/main.py`)**: Implemented `POST /api/ask` (true SSE via worker thread + `asyncio.Queue` emitting `trace`, `answer`, `error`, `done`), `POST /api/ask/sync`, `GET /api/health` (60s-cached Pinecone stats probe), `GET /api/info`, and `GET /api/examples` (serving `backend/app/examples.json` placeholder until P10-test).
  - **Guardrails & Demo Compliance (`backend/app/config.py`, `main.py`)**: Enforced `API_MAX_INPUT_CHARS=500` (422), per-IP sliding-window RPM (`API_RATE_LIMIT_RPM=10`, respecting `TRUST_PROXY`) returning 429 + `Retry-After`, disk-persisted `DEMO_DAILY_QUESTION_CAP=50` + `QuotaExhausted` mapping returning 503 + `Retry-After`, CORS from env, privacy-safe request hashing in logs, security headers, and strict `<=25` word snippet truncation (`truncate_snippet_words` + verbatim-run guard) in `KNOWLEDGE_BASE=open` mode.
  - **Verification**: `scripts/api_smoke.py --local-stub` + mocked `TestClient` suite passed (`69 passed in 11.56s`).

## Phase 8 — React + Vite + Tailwind Frontend
- **What was built**:
  - **UI & Streaming (`frontend/src/`)**: Built a responsive (`>= 360px`) React + TypeScript + Tailwind CSS UI without external component or state-management libraries (`prefers-color-scheme` light/dark support). Implemented `POST /api/ask` SSE consumption with `AbortController` cancellation (`src/lib/sse.ts`), collapsible node-by-node `TraceTimeline`, safe plain-text `[n]` citation chip parsing without `dangerouslySetInnerHTML` (`src/lib/citations.ts`, `CitationsPanel.tsx`), deterministic confidence badge tooltip (`BadgeStrip.tsx`), `/api/examples` recorded-run cards (`ExamplesBar.tsx`), 500-char counter, and 429/503 capacity alerts (`docs/FRONTEND.md`).
  - **Verification**: ESLint (`npm run lint`), Vitest (`5 passed` in `src/test/`), and TypeScript/Vite production build (`npm run build`).

## Phase 9 & L1 — Observability, Docker, CI, Load-Test Stub & Perf Fixes (Code)
- **What was built**:
  - **Observability (`backend/app/observability.py`, `llm.py`, `main.py`)**: Integrated Langfuse v5 OpenTelemetry spans/generations with graceful offline/pytest fallback, FastAPI lifespan `flush()`, and automatic prompt/output redaction when `KNOWLEDGE_BASE=open`.
  - **Containerization & CI (`Dockerfile`, `.dockerignore`, `docker-compose.yml`, `pyproject.toml`, `.github/workflows/{ci,eval_smoke}.yml`, `requirements.lock`)**: Added Python 3.11-slim backend image pre-baking `BAAI/bge-small-en-v1.5` weights, local compose stack, ruff lint/secret-scan/test GitHub Actions workflow, and manual-dispatch stub smoke check.
  - **L1 Stub Mode & Performance (`backend/app/stub.py`, `locustfile.py`, `embeddings.py`, `scripts/{check_no_secrets,measure_startup}.py`)**: Added deterministic `LLM_STUB=1` mode exercising BGE query embedding + LRU cache (`@lru_cache(maxsize=512)` on `_embed_query_cached`), hybrid RRF, LangGraph SSE, and rate limiters; added thread-pool offloading + concurrency semaphore in FastAPI (`API_MAX_CONCURRENT_REQUESTS=8`).
  - **Verification**: `ruff check` (`All checks passed!`), `check_no_secrets.py` (`0` hits), `compileall`, `pytest` (`73 passed in 19.20s`), and `measure_startup.py` (`import_s=6.416 health_s=0.035 total_s=6.452 status=200`).

## Phase 10 & G1 — Deployment, Open Corpus CLI & Distilled Grader (Code)
- **What was built**:
  - **Deployment & Open Demo (`deploy/README.md`, `render.yaml`, `frontend/vercel.json`, `docs/DEPLOY.md`, `scripts/{ingest_open,record_examples}.py`)**: Added free-tier HF Spaces Docker, Render Blueprint, and Vercel SPA configurations. `scripts/ingest_open.py` builds local open-corpus `chunks.jsonl` and `bm25.pkl` by default (dry-run) and writes Pinecone namespace `open-nist` only with `--apply`; `scripts/record_examples.py` refuses unless `KNOWLEDGE_BASE=open`.
  - **Distilled Grader (`backend/app/graph/distilled_grader.py`, `nodes_v2.py`, `builder_v2.py`, `training/{build_data,train_grader,COLAB_INSTRUCTIONS.md}`, `docs/MODEL_CARD.md`)**: Implemented leak-safe dev-only pair builder (excluding gold page +/- 1 adjacent pages + exporting 10% label-noise audit CSV), Colab T4 sequence-classifier training script (`--dry-run` validated), and `"agentic_distilled"` (`GRADER_BACKEND=distilled`, post-hoc) integrated without altering frozen Phase 5 prompts.
  - **Verification**: Mocked tests in `backend/tests/test_distilled_grader.py` + full suite (`76 passed in 15.20s`), `ruff check`, and `check_no_secrets.py`.

## Final (F1) — Documentation, MIT License & Copyright / Secret Safety Scans
- **What was built**:
  - **Safety Scans (`scripts/check_no_book_text.py`, `scripts/check_no_secrets.py`)**: Added automated 20-word n-gram scan against `data/processed/chunks.jsonl` alongside regex/env key leak checks over all git-tracked files.
  - **Documentation (`README.md`, `LICENSE`, `docs/DESIGN_DECISIONS.md`, `docs/RESUME.md`)**: Replaced placeholder README with verified architecture diagram, explicit dataset curation/limitation disclosures (`12 dev / 28 test`), and honest `"Not run yet"` status placeholders for all pending live-quota testing phases (`Phase D`, `P6-test`, `R1-test`, `L1`, `P10-test`, `G1-test`).
