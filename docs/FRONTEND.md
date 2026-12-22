# VeriRAG Frontend (Phase 8)

Lightweight React + TypeScript + Vite + Tailwind CSS chat UI for VeriRAG. Built with zero UI component or state-management libraries.

## Architecture & UX
- **Environment**: Configure `VITE_API_BASE` in `frontend/.env` (default `http://127.0.0.1:8000`).
- **Live SSE Streaming (`src/lib/sse.ts`)**: Streams `POST /api/ask` via `fetch` + `ReadableStream` + `AbortController` (`Stop` button cancels mid-stream) and updates the collapsible `Execution Trace` timeline node-by-node (`guardrail`, `router`, `retrieve`, `grade`, `generate`, `faithfulness`, `postprocess`).
- **Plain-Text Answer & Citation Chips (`src/lib/citations.ts`, `src/components/CitationsPanel.tsx`)**: Never uses `dangerouslySetInnerHTML`. Splits plain answer text at `[n]` markers that map to retrieved sources; clicking a `[n]` chip highlights its citation card below (`chapter`/page range or validated `http(s)://` web link).
- **Confidence & Guardrails (`src/components/BadgeStrip.tsx`)**: Shows `final_status`, deterministic `confidence` (`high`/`medium`/`low`) with hover/focus reason tooltip, `hardened` warning indicator, and `Recorded run` tag.
- **Recorded Runs & Capacity Handling (`src/components/ExamplesBar.tsx`)**: Fetches `/api/examples` so visitors can inspect recorded outputs even when live daily quota is exhausted, and displays friendly HTTP 429 / 503 banners with `Retry-After` hints.
- **Accessibility & Theme**: Responsive down to `360px`, supports `prefers-color-scheme: light | dark`, and disables submission beyond `API_MAX_INPUT_CHARS` (500 chars).

## Local Commands (PowerShell)
```powershell
cd frontend
npm install
npm run dev      # http://localhost:5173
npm run lint
npm test         # Vitest unit + component tests
npm run build    # tsc -b && vite build -> frontend/dist/
```
