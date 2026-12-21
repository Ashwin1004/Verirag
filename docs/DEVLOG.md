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
  - `scripts/check_keys.py` executed cleanly; waiting on user to populate `.env` and confirm all 5 service checks pass.
