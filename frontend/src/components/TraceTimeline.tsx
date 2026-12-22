import { useState } from "react";
import type { TraceEvent } from "../types";

interface Props {
  trace: TraceEvent[];
  streaming: boolean;
}

export function TraceTimeline({ trace, streaming }: Props) {
  const [expanded, setExpanded] = useState(false);
  if (trace.length === 0 && !streaming) return null;

  const isOpen = streaming ? true : expanded;
  const totalMs = trace.reduce(
    (acc, ev) => acc + (typeof ev.latency_ms === "number" ? ev.latency_ms : 0),
    0,
  );
  const secondsLabel = totalMs >= 1000 ? `${(totalMs / 1000).toFixed(2)}s` : `${totalMs.toFixed(0)}ms`;

  return (
    <div className="mb-3">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={isOpen}
        className="inline-flex items-center gap-2 rounded-full border border-slate-200/80 bg-slate-100/70 px-3 py-1 text-xs font-medium text-slate-600 transition hover:bg-slate-200/70 dark:border-slate-800 dark:bg-slate-800/60 dark:text-slate-300 dark:hover:bg-slate-800"
      >
        <span
          className={`h-1.5 w-1.5 rounded-full ${
            streaming ? "animate-pulse bg-indigo-500" : "bg-emerald-500"
          }`}
        />
        <span>
          {streaming
            ? `Thinking (${trace.length} ${trace.length === 1 ? "step" : "steps"})...`
            : `Verified in ${secondsLabel} (${trace.length} steps)`}
        </span>
        <svg
          viewBox="0 0 20 20"
          fill="currentColor"
          className={`h-3.5 w-3.5 text-slate-400 transition-transform ${isOpen ? "rotate-90" : ""}`}
        >
          <path
            fillRule="evenodd"
            d="M7.21 14.77a.75.75 0 01.02-1.06L11.168 10 7.23 6.29a.75.75 0 111.04-1.08l4.5 4.25a.75.75 0 010 1.08l-4.5 4.25a.75.75 0 01-1.06-.02z"
            clipRule="evenodd"
          />
        </svg>
      </button>

      {isOpen && (
        <div className="mt-2 rounded-xl border border-slate-200/80 bg-slate-50/80 px-3.5 py-2 text-xs dark:border-slate-800 dark:bg-slate-900/60">
          <ol className="divide-y divide-slate-200/60 dark:divide-slate-800/60">
            {trace.map((ev, i) => (
              <li key={`${ev.node}-${i}`} className="flex flex-wrap items-center justify-between gap-2 py-1.5">
                <div className="flex min-w-0 items-center gap-2">
                  <span className="font-mono text-[11px] font-semibold text-indigo-600 dark:text-indigo-400">
                    {ev.node}
                  </span>
                  {ev.decision && (
                    <span className="font-medium text-slate-800 dark:text-slate-200">
                      {String(ev.decision)}
                    </span>
                  )}
                  {ev.detail && (
                    <span className="max-w-sm truncate text-slate-500 dark:text-slate-400" title={String(ev.detail)}>
                      {String(ev.detail)}
                    </span>
                  )}
                </div>
                <div className="flex shrink-0 items-center gap-2 font-mono text-[11px] text-slate-400">
                  {typeof ev.latency_ms === "number" && <span>{ev.latency_ms.toFixed(0)}ms</span>}
                  {typeof ev.tokens === "number" && ev.tokens > 0 && <span>{ev.tokens} tok</span>}
                </div>
              </li>
            ))}
          </ol>
        </div>
      )}
    </div>
  );
}
