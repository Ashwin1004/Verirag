import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";
import { AnswerBody } from "./components/AnswerBody";
import { BadgeStrip } from "./components/BadgeStrip";
import { CitationsPanel } from "./components/CitationsPanel";
import { ExamplesBar } from "./components/ExamplesBar";
import { TraceTimeline } from "./components/TraceTimeline";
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

  async function submitQuestion() {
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

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    void submitQuestion();
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void submitQuestion();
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
    <div className="min-h-screen bg-gradient-to-b from-slate-50 via-white to-slate-100 dark:from-[#070b14] dark:via-[#0b1120] dark:to-[#070b14]">
      <header className="sticky top-0 z-20 border-b border-slate-200/80 bg-white/80 backdrop-blur-md dark:border-slate-800/80 dark:bg-[#070b14]/85">
        <div className="mx-auto flex max-w-4xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 text-white shadow-md shadow-indigo-500/20">
              <svg viewBox="0 0 24 24" className="h-5 w-5 fill-none stroke-current" strokeWidth="2">
                <path strokeLinecap="round" strokeLinejoin="round" d="M12 3l7 4v5c0 5-3.5 8.5-7 9-3.5-.5-7-4-7-9V7l7-4z" />
                <path strokeLinecap="round" strokeLinejoin="round" d="M9 12l2 2 4-4" />
              </svg>
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight text-slate-900 sm:text-xl dark:text-white">
                VeriRAG
              </h1>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Self-correcting Agentic RAG with guardrails &amp; confidence
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            {info && (
              <>
                <span
                  className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-medium ${
                    info.stub_mode
                      ? "border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-500/30 dark:bg-amber-500/15 dark:text-amber-300"
                      : "border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-500/30 dark:bg-emerald-500/15 dark:text-emerald-300"
                  }`}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      info.stub_mode ? "bg-amber-500" : "bg-emerald-500"
                    }`}
                  />
                  {info.stub_mode ? "Stub Mode (Offline)" : "Live Models"}
                </span>
                <span className="rounded-full border border-slate-200 bg-slate-100 px-2.5 py-1 font-mono text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
                  KB: {info.knowledge_base}
                </span>
                <span className="hidden rounded-full border border-slate-200 bg-slate-100 px-2.5 py-1 font-mono text-slate-700 sm:inline-block dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
                  {info.retrieval_mode}
                </span>
              </>
            )}
            {turns.length > 0 && !isStreaming && (
              <button
                type="button"
                onClick={() => setTurns([])}
                className="rounded-full border border-slate-200 bg-white px-2.5 py-1 font-medium text-slate-600 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700"
              >
                Clear
              </button>
            )}
          </div>
        </div>
      </header>

      <div className="mx-auto flex max-w-4xl flex-col gap-5 px-4 py-6 sm:px-6">
        {banner && (
          <div
            role="alert"
            className="rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-xs font-medium text-amber-900 shadow-sm dark:border-amber-500/40 dark:bg-amber-950/60 dark:text-amber-200"
          >
            {banner}
          </div>
        )}

        {info?.stub_mode && (
          <div className="rounded-xl border border-indigo-200/80 bg-indigo-50/60 px-4 py-2.5 text-xs text-indigo-900 dark:border-indigo-500/30 dark:bg-indigo-950/30 dark:text-indigo-200">
            Running with <code className="font-mono font-semibold">LLM_STUB=1</code> — responses use deterministic offline stubs without spending Groq/Gemini quota. Unset <code className="font-mono font-semibold">LLM_STUB</code> for live grounded answers.
          </div>
        )}

        <ExamplesBar
          examples={examples}
          knowledgeBase={info?.knowledge_base}
          onLoadRecorded={handleLoadRecorded}
          onPrefillQuestion={(q) => setQuestion(q)}
        />

        <form
          onSubmit={handleSubmit}
          className="rounded-2xl border border-slate-200 bg-white p-3.5 shadow-md shadow-slate-200/40 transition focus-within:border-indigo-400 focus-within:ring-2 focus-within:ring-indigo-500/15 dark:border-slate-800 dark:bg-slate-900/90 dark:shadow-none dark:focus-within:border-indigo-500/60"
        >
          <label htmlFor="question-input" className="sr-only">
            Ask a question
          </label>
          <textarea
            id="question-input"
            rows={2}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask a question grounded in the knowledge base... (Enter to send, Shift+Enter for newline)"
            className="w-full resize-none border-0 bg-transparent px-1 py-1 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none dark:text-slate-100 dark:placeholder:text-slate-500"
          />
          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5 dark:border-slate-800/80">
            <span
              className={`font-mono text-[11px] ${
                question.trim().length > maxChars
                  ? "font-semibold text-rose-600 dark:text-rose-400"
                  : "text-slate-400 dark:text-slate-500"
              }`}
            >
              {question.trim().length} / {maxChars} chars
            </span>
            <div className="flex items-center gap-2">
              {isStreaming && (
                <button
                  type="button"
                  onClick={handleStop}
                  className="rounded-xl border border-rose-300 bg-rose-50 px-3.5 py-1.5 text-xs font-semibold text-rose-700 transition hover:bg-rose-100 dark:border-rose-500/40 dark:bg-rose-500/15 dark:text-rose-300"
                >
                  Stop
                </button>
              )}
              <button
                type="submit"
                disabled={isStreaming || !question.trim() || question.trim().length > maxChars}
                className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 px-4 py-1.5 text-xs font-semibold text-white shadow-sm shadow-indigo-500/25 transition hover:from-indigo-500 hover:to-violet-500 disabled:cursor-not-allowed disabled:opacity-45"
              >
                <span>{isStreaming ? "Thinking..." : "Ask VeriRAG"}</span>
              </button>
            </div>
          </div>
        </form>

        {turns.length === 0 ? (
          <div className="grid gap-3 pt-2 sm:grid-cols-3">
            <div className="rounded-2xl border border-slate-200/80 bg-white/70 p-4 dark:border-slate-800/80 dark:bg-slate-900/50">
              <div className="text-xs font-semibold text-indigo-600 dark:text-indigo-400">Hybrid Retrieval</div>
              <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                Combines BGE-small Pinecone cosine search + BM25 via RRF and Cohere reranking.
              </p>
            </div>
            <div className="rounded-2xl border border-slate-200/80 bg-white/70 p-4 dark:border-slate-800/80 dark:bg-slate-900/50">
              <div className="text-xs font-semibold text-emerald-600 dark:text-emerald-400">Self-Correction</div>
              <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                Grades evidence before answering, rewrites weak queries, falls back to Tavily, or refuses.
              </p>
            </div>
            <div className="rounded-2xl border border-slate-200/80 bg-white/70 p-4 dark:border-slate-800/80 dark:bg-slate-900/50">
              <div className="text-xs font-semibold text-violet-600 dark:text-violet-400">Safety &amp; Faithfulness</div>
              <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                Injection guardrails, claim-level verification, and deterministic confidence signals.
              </p>
            </div>
          </div>
        ) : (
          <main className="space-y-6">
            {turns.map((turn) => {
              const resp = turn.response;
              const citations = resp?.citations ?? [];
              const activeCit = activeCitMap[turn.id] ?? null;

              return (
                <article key={turn.id} className="space-y-3">
                  {/* Right-aligned user bubble */}
                  <div className="flex justify-end">
                    <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-gradient-to-br from-indigo-600 to-violet-600 px-4 py-2.5 text-sm font-medium text-white shadow-sm">
                      {turn.question}
                    </div>
                  </div>

                  {/* Left-aligned assistant card */}
                  <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm sm:p-5 dark:border-slate-800 dark:bg-slate-900/90">
                    {resp && (
                      <>
                        <BadgeStrip
                          finalStatus={resp.final_status}
                          confidence={resp.confidence}
                          confidenceReasons={resp.confidence_reasons}
                          guardRisk={resp.guard_risk}
                          hardenedMode={resp.hardened_mode}
                          recordedRun={turn.recordedRun}
                          latencyS={resp.latency_s}
                        />
                        <div className="mt-3">
                          <AnswerBody
                            answer={resp.answer}
                            citations={citations}
                            onSelectCitation={(n) =>
                              setActiveCitMap((prev) => ({ ...prev, [turn.id]: n }))
                            }
                          />
                        </div>
                      </>
                    )}

                    {turn.status === "streaming" && !resp && (
                      <div className="flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
                        <span className="h-2 w-2 animate-ping rounded-full bg-indigo-500" />
                        <span>Running VeriRAG pipeline...</span>
                      </div>
                    )}

                    {turn.errorMessage && (
                      <div className="mt-2 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800 dark:border-rose-500/30 dark:bg-rose-950/50 dark:text-rose-200">
                        {turn.errorMessage}
                      </div>
                    )}

                    <CitationsPanel
                      citations={citations}
                      activeCitation={activeCit}
                      onSelect={(n) => setActiveCitMap((prev) => ({ ...prev, [turn.id]: n }))}
                    />

                    <TraceTimeline trace={turn.trace} streaming={turn.status === "streaming"} />
                  </div>
                </article>
              );
            })}
          </main>
        )}
      </div>
    </div>
  );
}
