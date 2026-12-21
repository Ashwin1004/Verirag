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



