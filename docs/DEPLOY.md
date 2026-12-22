# Deploying VeriRAG (Free Tier)

Public deployments **must** run against the open NIST corpus (`KNOWLEDGE_BASE=open`), never the copyrighted textbook index.

## 1. Prepare Open Corpus (Local)
1. Download public-domain NIST PDFs (for example FIPS 197, FIPS 202, FIPS 203, FIPS 204, FIPS 205) into `data/open/documents/`.
2. Dry-run local chunking and BM25 construction:
   ```powershell
   python scripts/ingest_open.py
   ```
3. Index vectors into Pinecone namespace `open-nist`:
   ```powershell
   python scripts/ingest_open.py --apply --reset
   ```
4. Record curated fallback examples (enforce `KNOWLEDGE_BASE=open` + `<=25` word snippets):
   ```powershell
   $env:KNOWLEDGE_BASE='open'; python scripts/record_examples.py
   ```

## 2. Backend Hosting (Hugging Face Spaces Docker or Render)
- **Hugging Face Spaces**: Push repo contents with `deploy/README.md` copied as Space `README.md`, set secrets in Space Settings, and wait for port `7860` `/api/health`.
- **Render**: Connect repo and deploy via `render.yaml` Blueprint (`plan: free`, Docker).
- Ensure `TRUST_PROXY=true` behind reverse proxies so `API_RATE_LIMIT_RPM` tracks real visitor IPs rather than the proxy IP, and set `CORS_ORIGINS` to the deployed Vercel origin.

## 3. Frontend Hosting (Vercel)
1. Import repo in Vercel with **Root Directory** set to `frontend`.
2. Set `VITE_API_BASE=https://<your-backend-host>`.
3. `frontend/vercel.json` configures Vite build, SPA rewrite, and security headers automatically.
