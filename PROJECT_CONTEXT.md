# VeriRAG — Project Context

## PROJECT
VeriRAG is a self-correcting Agentic RAG assistant. It routes each question, retrieves with hybrid search plus reranking, grades whether the evidence is sufficient, rewrites the query and retries (bounded), falls back to web search, and finally refuses to answer instead of hallucinating. Every step is traced and benchmarked against a plain-RAG baseline on a custom evaluation set.

## TIMELINE
The whole project must be finished in 2 days. Prefer simple, working solutions over clever ones. No unnecessary abstractions.

## STACK (fixed, do not substitute without asking)
- Orchestration: LangGraph + LangChain
- LLM for pipeline: GPT-OSS-20B via Groq. LLM for evaluation judge: a larger Groq model (different from the pipeline model). Before hardcoding any model ID, query Groq's models list and pick the current correct IDs; put them in config.
- Embeddings: BGE (BAAI/bge-small-en-v1.5 by default, configurable), via sentence-transformers or fastembed
- Vector DB: Pinecone (serverless, cosine)
- Keyword search: rank_bm25, index persisted to disk
- Reranker: hosted API only (Cohere Rerank or Pinecone hosted reranker), switchable in config. No local cross-encoder.
- Web search: Tavily
- Backend: Python 3.11+, FastAPI (built on Day 2)
- Frontend: React + Vite + Tailwind (built on Day 2)
- Observability: Langfuse (Day 2)
- Evaluation: custom LLM-as-judge scripts (do NOT use Ragas)

## ENVIRONMENT
Windows 11 using PowerShell. Use cross-platform paths (`pathlib`), give PowerShell-compatible commands, and never assume bash.

## FOLDER STRUCTURE
```text
verirag/
  backend/app/ (config.py, llm.py, retrieval/, graph/, baseline.py, cli.py)
  backend/ingest.py
  backend/tests/
  frontend/            (empty until Day 2)
  evals/               (dataset.jsonl, run_eval.py, metrics.py, results/)
  data/documents/      (my PDFs; gitignored if large)
  data/processed/      (chunks.jsonl, bm25 index; gitignored)
  scripts/
  docs/
  .env.example, .gitignore, requirements.txt, README.md, PROJECT_CONTEXT.md
```

## WORKING RULES
1. Work on ONE phase at a time. Stop at the end of each phase and wait for me. Never build ahead.
2. Never print, log or commit secrets. All secrets come from .env via a single config module. Confirm .env is gitignored before the first commit.
3. Every phase ends with a verification command whose real output you show me. If it fails, fix it before reporting done.
4. All tunable values (chunk size, overlap, top-k, max retries, model IDs, namespaces) live in config, never hardcoded in logic.
5. The baseline RAG pipeline must stay a separate, untouched callable so it remains the control group for evaluation.
6. Wrap every LLM and API call with retry and exponential backoff (Groq rate limits are expected) and a disk cache keyed by the request, so repeated eval runs do not re-spend calls.
7. Use type hints, small functions and clear logging. Add a short docstring to every public function.
8. Commit at the end of each phase with the message "phase N: <summary>" and push to origin main.
9. If something in my instructions is ambiguous or a library API has changed, check the current documentation rather than guessing, and tell me what you chose.
10. Keep a running docs/DEVLOG.md. After each phase, append what was built, what broke, and how it was fixed. This is interview material.

## ADDENDUM (supersedes earlier text where it conflicts)
1. FREE TIERS ONLY. I cannot pay. Every LLM call goes through llm.py, which enforces per-model quotas, caches on disk, and raises QuotaExhausted instead of sleeping for hours. Roles (router, grader, rewrite, generator, judge, faithfulness, guard) are separate models set in .env; the judge must never be the same model as the generator. Never hardcode a model name outside config.
2. BUILD vs TEST. Build prompts write code and run only compile checks and mocked unit tests (fake clients, fake clock). Real LLM, Tavily, Cohere or Pinecone-write calls happen only when a prompt is marked as a testing prompt.
3. FROZEN VARIANTS. After the commit tagged eval-freeze, the variants baseline, hybrid, graded and agentic, their prompts, thresholds and the dataset must never change. New work becomes a NEW variant (agentic_v2, agentic_distilled). Any variant designed after seeing test results is labelled "post-hoc" in all docs. Add a unit test that hashes the prompts of frozen variants.
4. DATA. The knowledge base for evaluation is a copyrighted textbook. It, its chunks, evals/dataset.jsonl, review files, result JSON files, grader logs and any training data derived from it are gitignored and never published. The PUBLIC DEMO uses a separate open corpus (NIST publications) selected by KNOWLEDGE_BASE=open|textbook, with its own Pinecone namespace and its own description text (KB_DESCRIPTION) used by the router. In demo mode no response may contain more than 25 consecutive words of source text.
5. HONESTY. No number may appear in README, docs or resume text unless it comes from a results file in the repo. Report n and 95 percent bootstrap intervals. State limitations plainly: 28 test questions (14 book, 7 web, 7 unanswerable), no questions from Chapter 8, few from Chapters 1, 4 and 9, retrieval mode chosen using all book questions, which model played which role.
6. SECRETS. Secrets only in .env. Before every commit run git status and confirm no .env, data, result or key-like strings are staged.
7. Keep docs/DEVLOG.md updated after every phase, including what broke and how it was fixed.

