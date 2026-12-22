import { FormEvent, useEffect, useRef, useState } from "react";
import { BadgeStrip } from "./components/BadgeStrip";
import { CitationsPanel } from "./components/CitationsPanel";
import { ExamplesBar } from "./components/ExamplesBar";
import { TraceTimeline } from "./components/TraceTimeline";
import { splitTextWithCitations } from "./lib/citations";
import { ApiRateOrCapacityError, streamQuestion } from "./lib/sse";
import type { ChatTurn, ExampleItem, InfoPayload } from "./types";

const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";
const DEFAULT_MAX_CHARS = 500;

export default function App() {
  const [question, setQuestion] = useState("");
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [examples, setExamples] = useState<ExampleItem[]>([]);
  const [info, setInfo] = useState<InfoPayload | null>(null);
  const [banner, setBanner] = useState<string | null>(null);
  const [activeCitMap, setActiveCitMap] = useState<Record<string, number | null>>({});
  const abortRef = useRef<AbortController | null>(null);

  const maxChars = info?.max_input_chars ?? DEFAULT_MAX_CHARS;
  const isStreaming = turns.some((t) => t.status === "streaming");

  useEffect(() => {
    let cancelled = false;
    fetch(`${API_BASE.replace(/\/$/, "")}/api/info`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data: InfoPayload | null) => {
        if (!cancelled && data) setInfo(data);
      })
      .catch(() => undefined);

    fetch(`${API_BASE.replace(/\/$/, "")}/api/examples`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data: { examples?: ExampleItem[] } | null) => {
        if (!cancelled && data?.examples) setExamples(data.examples);
      })
      .catch(() => undefined);

    return () => {
      cancelled = true;
    };
  }, []);

  function updateTurn(id: string, updater: (prev: ChatTurn) => ChatTurn) {
    setTurns((prev) => prev.map((t) => (t.id === id ? updater(t) : t)));
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || trimmed.length > maxChars || isStreaming) return;

    setBanner(null);
    const id = `turn-${Date.now()}`;
    const controller = new AbortController();
    abortRef.current = controller;

    setTurns((prev) => [...prev, { id, question: trimmed, status: "streaming", trace: [] }]);
    setQuestion("");

    try {
      await streamQuestion(API_BASE, trimmed, controller.signal, {
        onTrace(ev) {
          updateTurn(id, (t) => ({ ...t, trace: [...t.trace, ev] }));
        },
        onAnswer(payload) {
          updateTurn(id, (t) => ({
            ...t,
            status: "done",
            response: payload,
            trace: payload.trace && payload.trace.length > 0 ? payload.trace : t.trace,
          }));
        },
        onError(detail, status) {
          if (status === 503 || status === 429) {
            setBanner(detail);
          }
          updateTurn(id, (t) => ({ ...t, status: "error", errorMessage: detail }));
        },
        onDone() {
          updateTurn(id, (t) => (t.status === "streaming" ? { ...t, status: "done" } : t));
        },
      });
    } catch (err) {
      if ((err as Error).name === "AbortError") {
        updateTurn(id, (t) => ({ ...t, status: "aborted", errorMessage: "Cancelled by user." }));
      } else if (err instanceof ApiRateOrCapacityError) {
        const retryNote = err.retryAfterSeconds ? ` (retry after ~${err.retryAfterSeconds}s)` : "";
        const msg = `${err.message}${retryNote}`;
        setBanner(msg);
        updateTurn(id, (t) => ({ ...t, status: "error", errorMessage: msg }));
      } else {
        const msg = err instanceof Error ? err.message : "Request failed.";
        updateTurn(id, (t) => ({ ...t, status: "error", errorMessage: msg }));
      }
    } finally {
      abortRef.current = null;
    }
  }

  function handleStop() {
    abortRef.current?.abort();
  }

  function handleLoadRecorded(ex: ExampleItem) {
    setBanner(null);
    const id = `rec-${ex.id}-${Date.now()}`;
    setTurns((prev) => [
      ...prev,
      {
        id,
        question: ex.question,
        status: "done",
        trace: ex.trace ?? [],
        response: ex,
        recordedRun: true,
      },
    ]);
  }

  return (
    <div className="min-h-screen px-3 py-4 sm:px-6 sm:py-6">
      <div className="mx-auto flex max-w-4xl flex-col gap-4">
        <header className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3 dark:border-slate-800">
          <div>
            <h1 className="text-xl font-bold tracking-tight sm:text-2xl">VeriRAG</h1>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              Self-correcting Agentic RAG with hybrid retrieval, grading, guardrails &amp; confidence
            </p>
          </div>
          {info && (
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="rounded-md bg-slate-200 px-2 py-1 font-mono dark:bg-slate-800">
                KB: {info.knowledge_base}
              </span>
              <span className="rounded-md bg-slate-200 px-2 py-1 font-mono dark:bg-slate-800">
                {info.retrieval_mode}
              </span>
            </div>
          )}
        </header>

        {banner && (
          <div
            role="alert"
            className="rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900 dark:border-amber-800 dark:bg-amber-950/60 dark:text-amber-200"
          >
            {banner}
          </div>
        )}

        <ExamplesBar
          examples={examples}
          onLoadRecorded={handleLoadRecorded}
          onPrefillQuestion={(q) => setQuestion(q)}
        />

        <form onSubmit={handleSubmit} className="rounded-xl border border-slate-200 bg-white p-3 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <label htmlFor="question-input" className="sr-only">
            Ask a question
          </label>
          <textarea
            id="question-input"
            rows={2}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a question grounded in the knowledge base..."
            className="w-full resize-y rounded-lg border border-slate-300 bg-slate-50 px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
          />
          <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
            <span
              className={`text-xs ${
                question.trim().length > maxChars
                  ? "font-semibold text-rose-600 dark:text-rose-400"
                  : "text-slate-500 dark:text-slate-400"
              }`}
            >
              {question.trim().length} / {maxChars} chars
            </span>
            <div className="flex items-center gap-2">
              {isStreaming && (
                <button
                  type="button"
                  onClick={handleStop}
                  className="rounded-lg border border-rose-300 bg-rose-50 px-3 py-1.5 text-xs font-semibold text-rose-700 hover:bg-rose-100 dark:border-rose-800 dark:bg-rose-950 dark:text-rose-200"
                >
                  Stop
                </button>
              )}
              <button
                type="submit"
                disabled={isStreaming || !question.trim() || question.trim().length > maxChars}
                className="rounded-lg bg-indigo-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {isStreaming ? "Streaming..." : "Ask VeriRAG"}
              </button>
            </div>
          </div>
        </form>

        <main className="space-y-4">
          {turns.map((turn) => {
            const resp = turn.response;
            const citations = resp?.citations ?? [];
            const segments = resp ? splitTextWithCitations(resp.answer, citations) : [];
            const activeCit = activeCitMap[turn.id] ?? null;

            return (
              <article
                key={turn.id}
                className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900"
              >
                <div className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  {turn.question}
                </div>

                {resp && (
                  <div className="mt-2">
                    <BadgeStrip
                      finalStatus={resp.final_status}
                      confidence={resp.confidence}
                      confidenceReasons={resp.confidence_reasons}
                      guardRisk={resp.guard_risk}
                      hardenedMode={resp.hardened_mode}
                      recordedRun={turn.recordedRun}
                      latencyS={resp.latency_s}
                    />
                    <div className="mt-3 whitespace-pre-wrap text-sm leading-relaxed text-slate-800 dark:text-slate-200">
                      {segments.map((seg, idx) =>
                        seg.kind === "text" ? (
                          <span key={idx}>{seg.value}</span>
                        ) : (
                          <button
                            key={idx}
                            type="button"
                            onClick={() =>
                              setActiveCitMap((prev) => ({ ...prev, [turn.id]: seg.n }))
                            }
                            className="mx-0.5 inline-flex items-center rounded bg-indigo-100 px-1.5 py-0.5 text-xs font-semibold text-indigo-800 hover:bg-indigo-200 dark:bg-indigo-950 dark:text-indigo-200"
                          >
                            [{seg.n}]
                          </button>
                        ),
                      )}
                    </div>
                  </div>
                )}

                {turn.errorMessage && (
                  <div className="mt-2 rounded bg-rose-50 px-2.5 py-1.5 text-xs text-rose-800 dark:bg-rose-950/60 dark:text-rose-200">
                    {turn.errorMessage}
                  </div>
                )}

                <CitationsPanel
                  citations={citations}
                  activeCitation={activeCit}
                  onSelect={(n) => setActiveCitMap((prev) => ({ ...prev, [turn.id]: n }))}
                />

                <TraceTimeline trace={turn.trace} streaming={turn.status === "streaming"} />
              </article>
            );
          })}
        </main>
      </div>
    </div>
  );
}
