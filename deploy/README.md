---
title: VeriRAG
emoji: 🔎
colorFrom: indigo
colorTo: slate
sdk: docker
app_port: 7860
pinned: false
---

# VeriRAG Backend Space

Hosted FastAPI + LangGraph Agentic RAG API backed by the public open-corpus NIST index (`KNOWLEDGE_BASE=open`).

Required Space Secrets:
- `GROQ_API_KEY`
- `GEMINI_API_KEY`
- `PINECONE_API_KEY`
- `PINECONE_INDEX`
- `COHERE_API_KEY`
- `TAVILY_API_KEY`

Optional Space Variables:
- `KNOWLEDGE_BASE=open`
- `OPEN_PINECONE_NAMESPACE=open-nist`
- `KB_DESCRIPTION=Public NIST post-quantum and cryptographic FIPS publications (FIPS 202, 203, 204, 205)`
- `CORS_ORIGINS=https://<your-vercel-app>.vercel.app`
- `TRUST_PROXY=true`
- `DEMO_DAILY_QUESTION_CAP=50`
- `SNIPPET_MAX_WORDS=25`
