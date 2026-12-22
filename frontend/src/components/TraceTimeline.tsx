import { useState } from "react";
import type { TraceEvent } from "../types";

interface Props {
  trace: TraceEvent[];
  streaming: boolean;
}

export function TraceTimeline({ trace, streaming }: Props) {
  const [open, setOpen] = useState<boolean>(true);
  if (trace.length === 0 && !streaming) return null;

  return (
    <div className="mt-3 rounded-lg border border-slate-200 bg-slate-50/80 dark:border-slate-800 dark:bg-slate-900/70">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between px-3 py-2 text-left text-xs font-medium text-slate-700 dark:text-slate-300"
        aria-expanded={open}
      >
        <span>
          Execution Trace ({trace.length} {trace.length === 1 ? "step" : "steps"})
          {streaming ? " — running..." : ""}
        </span>
        <span className="text-slate-500">{open ? "Hide" : "Show"}</span>
      </button>
      {open && (
        <ol className="divide-y divide-slate-200 border-t border-slate-200 px-3 py-1 text-xs dark:divide-slate-800 dark:border-slate-800">
          {trace.map((ev, i) => (
            <li key={`${ev.node}-${i}`} className="flex flex-wrap items-baseline justify-between gap-2 py-1.5">
              <div className="flex flex-wrap items-center gap-2">
                <span className="rounded bg-indigo-100 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-800 dark:bg-indigo-950 dark:text-indigo-200">
                  {ev.node}
                </span>
                {ev.decision && (
                  <span className="font-medium text-slate-800 dark:text-slate-200">
                    {String(ev.decision)}
                  </span>
                )}
                {ev.detail && (
                  <span className="text-slate-600 dark:text-slate-400">
                    {String(ev.detail)}
                  </span>
                )}
              </div>
              <div className="flex items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
                {typeof ev.latency_ms === "number" && <span>{ev.latency_ms}ms</span>}
                {typeof ev.tokens === "number" && ev.tokens > 0 && <span>{ev.tokens} tok</span>}
                {ev.model && <span className="hidden sm:inline font-mono">{String(ev.model)}</span>}
              </div>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
