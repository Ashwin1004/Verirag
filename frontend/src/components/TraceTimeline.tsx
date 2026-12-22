import { useState } from "react";
import type { TraceEvent } from "../types";

interface Props {
  trace: TraceEvent[];
  streaming: boolean;
}

export function TraceTimeline({ trace, streaming }: Props) {
  const [manualToggle, setManualToggle] = useState<boolean | null>(null);
  if (trace.length === 0 && !streaming) return null;

  // Expanded automatically while streaming; collapsed cleanly once complete unless user toggles open.
  const open = manualToggle !== null ? manualToggle : streaming;
  const totalMs = trace.reduce((acc, ev) => acc + (typeof ev.latency_ms === "number" ? ev.latency_ms : 0), 0);
  const pathSummary = trace.map((ev) => ev.node).join(" -> ");

  return (
    <div className="mt-3 overflow-hidden rounded-xl border border-slate-200/80 bg-slate-50/70 dark:border-slate-800/80 dark:bg-slate-950/50">
      <button
        type="button"
        onClick={() => setManualToggle((prev) => !(prev !== null ? prev : streaming))}
        className="flex w-full items-center justify-between gap-3 px-3 py-2 text-left text-xs transition hover:bg-slate-100/70 dark:hover:bg-slate-900/70"
        aria-expanded={open}
      >
        <div className="flex min-w-0 items-center gap-2">
          <span
            className={`inline-block h-2 w-2 shrink-0 rounded-full ${
              streaming ? "animate-pulse bg-indigo-500" : "bg-emerald-500"
            }`}
          />
          <span className="font-medium text-slate-700 dark:text-slate-200">
            Execution Trace ({trace.length} {trace.length === 1 ? "step" : "steps"})
          </span>
          {!streaming && pathSummary && (
            <span className="hidden truncate font-mono text-[11px] text-slate-400 sm:inline dark:text-slate-500">
              {pathSummary}
            </span>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
          {totalMs > 0 && <span className="font-mono">{totalMs.toFixed(0)}ms</span>}
          <span className="rounded bg-slate-200/70 px-1.5 py-0.5 font-medium dark:bg-slate-800">
            {open ? "Hide" : "Inspect"}
          </span>
        </div>
      </button>
      {open && (
        <ol className="divide-y divide-slate-200/70 border-t border-slate-200/70 px-3 py-1 text-xs dark:divide-slate-800/70 dark:border-slate-800/70">
          {trace.map((ev, i) => (
            <li key={`${ev.node}-${i}`} className="flex flex-wrap items-baseline justify-between gap-2 py-2">
              <div className="flex min-w-0 flex-wrap items-center gap-2">
                <span className="rounded-md bg-indigo-100 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-700 dark:bg-indigo-500/15 dark:text-indigo-300">
                  {ev.node}
                </span>
                {ev.decision && (
                  <span className="font-medium text-slate-800 dark:text-slate-100">
                    {String(ev.decision)}
                  </span>
                )}
                {ev.detail && (
                  <span className="truncate max-w-md text-slate-500 dark:text-slate-400" title={String(ev.detail)}>
                    {String(ev.detail)}
                  </span>
                )}
              </div>
              <div className="flex shrink-0 items-center gap-2 font-mono text-[11px] text-slate-400 dark:text-slate-500">
                {typeof ev.latency_ms === "number" && <span>{ev.latency_ms.toFixed(1)}ms</span>}
                {typeof ev.tokens === "number" && ev.tokens > 0 && <span>{ev.tokens} tok</span>}
                {ev.model && <span className="hidden md:inline">{String(ev.model)}</span>}
              </div>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
