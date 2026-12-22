import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";
import { AnswerBody } from "./components/AnswerBody";
import { BadgeStrip } from "./components/BadgeStrip";
import { CitationsPanel } from "./components/CitationsPanel";
import { ExamplesBar } from "./components/ExamplesBar";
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
  const bottomRef = useRef<HTMLDivElement | null>(null);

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

  useEffect(() => {
    if (turns.length > 0) {
      bottomRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [turns]);

  function updateTurn(id: string, updater: (prev: ChatTurn) => ChatTurn) {
    setTurns((prev) => prev.map((t) => (t.id === id ? updater(t) : t)));
  }

  async function sendPrompt(rawText: string) {
    const trimmed = rawText.trim();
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
        updateTurn(id, (t) => ({ ...t, status: "aborted", errorMessage: "Stopped generating." }));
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
    void sendPrompt(question);
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void sendPrompt(question);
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
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900 dark:bg-[#090d16] dark:text-slate-100">
      {/* Clean Top Bar (ChatGPT / Claude style) */}
      <header className="sticky top-0 z-20 flex h-14 shrink-0 items-center justify-between border-b border-slate-200/70 bg-white/80 px-4 backdrop-blur-md sm:px-6 dark:border-slate-800/80 dark:bg-[#090d16]/85">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 text-white shadow-sm">
            <svg viewBox="0 0 24 24" className="h-4 w-4 fill-none stroke-current" strokeWidth="2.2">
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 3l7 4v5c0 5-3.5 8.5-7 9-3.5-.5-7-4-7-9V7l7-4z" />
              <path strokeLinecap="round" strokeLinejoin="round" d="M9 12l2 2 4-4" />
            </svg>
          </div>
          <span className="text-base font-semibold tracking-tight">VeriRAG</span>
          {info && (
            <span className="hidden rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-medium text-slate-500 sm:inline-block dark:bg-slate-800/80 dark:text-slate-400">
              {info.knowledge_base === "open" ? "Open NIST KB" : "Textbook KB"}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2 text-xs">
          {info?.stub_mode && (
            <span
              title="Backend started with LLM_STUB=1. Restart uvicorn without LLM_STUB for live model answers."
              className="inline-flex items-center gap-1.5 rounded-full border border-amber-300/70 bg-amber-50 px-2.5 py-1 text-[11px] font-medium text-amber-800 dark:border-amber-500/30 dark:bg-amber-500/10 dark:text-amber-300"
            >
              <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
              Offline Stub
            </span>
          )}
          {turns.length > 0 && !isStreaming && (
            <button
              type="button"
              onClick={() => {
                setTurns([]);
                setBanner(null);
              }}
              className="rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              + New chat
            </button>
          )}
        </div>
      </header>

      {/* Main Conversational Scroll Area */}
      <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col px-4 py-6 sm:px-6">
        {turns.length === 0 ? (
          <div className="my-auto flex flex-col items-center py-8 text-center">
            <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-2xl bg-gradient-to-br from-indigo-500 to-violet-600 text-white shadow-lg shadow-indigo-500/20">
              <svg viewBox="0 0 24 24" className="h-6 w-6 fill-none stroke-current" strokeWidth="2">
                <path strokeLinecap="round" strokeLinejoin="round" d="M12 3l7 4v5c0 5-3.5 8.5-7 9-3.5-.5-7-4-7-9V7l7-4z" />
                <path strokeLinecap="round" strokeLinejoin="round" d="M9 12l2 2 4-4" />
              </svg>
            </div>
            <h1 className="text-2xl font-semibold tracking-tight text-slate-900 sm:text-3xl dark:text-white">
              What would you like to explore?
            </h1>
            <p className="mt-2 max-w-lg text-sm text-slate-500 dark:text-slate-400">
              Ask any technical question. VeriRAG searches hybrid vector + BM25 indices, grades evidence, verifies claims, and cites exact pages.
            </p>
            <div className="mt-7 w-full text-left">
              <ExamplesBar
                examples={examples}
                knowledgeBase={info?.knowledge_base}
                onLoadRecorded={handleLoadRecorded}
                onAskQuestion={(q) => void sendPrompt(q)}
              />
            </div>
          </div>
        ) : (
          <div className="space-y-8 pb-6">
            {turns.map((turn) => {
              const resp = turn.response;
              const citations = resp?.citations ?? [];
              const activeCit = activeCitMap[turn.id] ?? null;

              return (
                <section key={turn.id} className="space-y-4">
                  {/* User Message Pill (ChatGPT / Claude clean right-aligned) */}
                  <div className="flex justify-end">
                    <div className="max-w-[82%] rounded-3xl bg-slate-200/80 px-4 py-2.5 text-[15px] text-slate-900 dark:bg-slate-800 dark:text-slate-100">
                      {turn.question}
                    </div>
                  </div>

                  {/* Assistant Editorial Column */}
                  <div className="flex items-start gap-3.5">
                    <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-indigo-500 to-violet-600 text-white shadow-sm">
                      <svg viewBox="0 0 24 24" className="h-3.5 w-3.5 fill-none stroke-current" strokeWidth="2.4">
                        <path strokeLinecap="round" strokeLinejoin="round" d="M9 12l2 2 4-4" />
                      </svg>
                    </div>
                    <div className="min-w-0 flex-1">
                      {turn.status === "streaming" && !resp && (
                        <div className="flex items-center gap-2 text-sm text-slate-400">
                          <span className="h-2 w-2 animate-ping rounded-full bg-indigo-500" />
                          <span>
                            {turn.trace.length > 0
                              ? `${turn.trace[turn.trace.length - 1].node}...`
                              : "Thinking..."}
                          </span>
                        </div>
                      )}

                      {resp && (
                        <>
                          <AnswerBody
                            answer={resp.answer}
                            citations={citations}
                            onSelectCitation={(n) =>
                              setActiveCitMap((prev) => ({ ...prev, [turn.id]: n }))
                            }
                          />
                          <CitationsPanel
                            citations={citations}
                            activeCitation={activeCit}
                            onSelect={(n) => setActiveCitMap((prev) => ({ ...prev, [turn.id]: n }))}
                          />
                          <BadgeStrip
                            finalStatus={resp.final_status}
                            confidence={resp.confidence}
                            confidenceReasons={resp.confidence_reasons}
                            guardRisk={resp.guard_risk}
                            hardenedMode={resp.hardened_mode}
                            recordedRun={turn.recordedRun}
                            latencyS={resp.latency_s}
                            trace={turn.trace}
                          />
                        </>
                      )}

                      {turn.errorMessage && (
                        <div className="mt-2 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-800 dark:border-rose-500/30 dark:bg-rose-950/50 dark:text-rose-200">
                          {turn.errorMessage}
                        </div>
                      )}
                    </div>
                  </div>
                </section>
              );
            })}
            <div ref={bottomRef} />
          </div>
        )}
      </main>

      {/* Bottom-Pinned Floating Composer (ChatGPT / Claude / Gemini ergonomics) */}
      <footer className="sticky bottom-0 z-10 bg-gradient-to-t from-slate-50 via-slate-50/95 to-transparent pb-4 pt-2 dark:from-[#090d16] dark:via-[#090d16]/95">
        <div className="mx-auto max-w-3xl px-4 sm:px-6">
          {banner && (
            <div
              role="alert"
              className="mb-2.5 rounded-xl border border-amber-300 bg-amber-50 px-3.5 py-2 text-xs font-medium text-amber-900 dark:border-amber-500/40 dark:bg-amber-950/70 dark:text-amber-200"
            >
              {banner}
            </div>
          )}

          <form
            onSubmit={handleSubmit}
            className="rounded-3xl border border-slate-200 bg-white px-4 py-3 shadow-lg shadow-slate-200/50 transition focus-within:border-indigo-400 focus-within:ring-2 focus-within:ring-indigo-500/15 dark:border-slate-800 dark:bg-slate-900 dark:shadow-none dark:focus-within:border-indigo-500/50"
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
              placeholder="Message VeriRAG..."
              className="w-full resize-none border-0 bg-transparent text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none dark:text-slate-100 dark:placeholder:text-slate-500"
            />
            <div className="mt-1.5 flex items-center justify-between gap-2">
              <span
                className={`font-mono text-[11px] ${
                  question.trim().length > maxChars
                    ? "font-semibold text-rose-600 dark:text-rose-400"
                    : "text-slate-400 dark:text-slate-500"
                }`}
              >
                {question.trim().length} / {maxChars}
              </span>

              <div className="flex items-center gap-2">
                {isStreaming ? (
                  <button
                    type="button"
                    onClick={handleStop}
                    aria-label="Stop"
                    className="inline-flex h-8 items-center gap-1.5 rounded-full bg-rose-600 px-3.5 text-xs font-semibold text-white transition hover:bg-rose-500"
                  >
                    Stop
                  </button>
                ) : (
                  <button
                    type="submit"
                    aria-label="Ask VeriRAG"
                    disabled={!question.trim() || question.trim().length > maxChars}
                    className="inline-flex h-8 w-8 items-center justify-center rounded-full bg-indigo-600 text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-400 dark:disabled:bg-slate-800 dark:disabled:text-slate-600"
                  >
                    <svg viewBox="0 0 20 20" fill="currentColor" className="h-4 w-4">
                      <path
                        fillRule="evenodd"
                        d="M10 17a.75.75 0 01-.75-.75V5.612L5.29 9.77a.75.75 0 01-1.08-1.04l5.25-5.5a.75.75 0 011.08 0l5.25 5.5a.75.75 0 11-1.08 1.04l-3.96-4.158V16.25A.75.75 0 0110 17z"
                        clipRule="evenodd"
                      />
                    </svg>
                  </button>
                )}
              </div>
            </div>
          </form>
        </div>
      </footer>
    </div>
  );
}
