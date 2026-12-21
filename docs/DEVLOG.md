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






