import { useState } from "react";
import type { TraceEvent } from "../types";

interface Props {
  finalStatus: string;
  confidence?: string | null;
  confidenceReasons?: string[];
  guardRisk?: string;
  hardenedMode?: boolean;
  recordedRun?: boolean;
  latencyS?: number;
  trace: TraceEvent[];
}

const CONFIDENCE_DOT: Record<string, string> = {
  high: "bg-emerald-500",
  medium: "bg-amber-500",
  low: "bg-rose-500",
};

export function BadgeStrip({
  finalStatus,
  confidence,
  confidenceReasons,
  guardRisk,
  hardenedMode,
  recordedRun,
  latencyS,
  trace,
}: Props) {
  const [traceOpen, setTraceOpen] = useState(false);

  // For casual direct replies, keep the UI pure chat — hide technical verification/confidence clutter.
  if (finalStatus === "answered_direct" && !recordedRun && !hardenedMode) {
    return null;
  }

  const reasons = confidenceReasons && confidenceReasons.length > 0 ? confidenceReasons : [];
  const tooltip = reasons.length > 0 ? reasons.join(" • ") : "Deterministic reliability check";

  return (
    <div className="mt-2.5 text-[11px] text-slate-400 dark:text-slate-500">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        {recordedRun && (
          <span className="rounded-full bg-violet-500/10 px-2 py-0.5 font-medium text-violet-600 dark:text-violet-300">
            Recorded run
          </span>
        )}

        {hardenedMode && (
          <span className="rounded-full bg-orange-500/10 px-2 py-0.5 font-medium text-orange-600 dark:text-orange-300">
            Hardened ({guardRisk})
          </span>
        )}

        {confidence && finalStatus !== "answered_direct" && (
          <span
            title={tooltip}
            tabIndex={0}
            aria-label={`Confidence: ${confidence}. ${tooltip}`}
            className="group relative inline-flex cursor-help items-center gap-1.5 hover:text-slate-600 dark:hover:text-slate-300"
          >
            <span className={`h-1.5 w-1.5 rounded-full ${CONFIDENCE_DOT[confidence] ?? "bg-slate-400"}`} />
            <span className="capitalize">{confidence} confidence</span>
            {reasons.length > 0 && (
              <span className="pointer-events-none invisible absolute bottom-full left-0 z-30 mb-2 w-72 rounded-xl border border-slate-200 bg-white/95 p-3 text-left text-[11px] font-normal text-slate-700 shadow-xl backdrop-blur group-hover:visible group-focus:visible dark:border-slate-700 dark:bg-slate-900/95 dark:text-slate-200">
                <div className="mb-1 font-semibold text-slate-900 dark:text-white">Confidence Signals</div>
                <ul className="list-disc space-y-1 pl-4">
                  {reasons.map((r, i) => (
                    <li key={i}>{r}</li>
                  ))}
                </ul>
              </span>
            )}
          </span>
        )}

        {trace.length > 0 && (
          <button
            type="button"
            onClick={() => setTraceOpen((v) => !v)}
            aria-expanded={traceOpen}
            className="inline-flex items-center gap-1 hover:text-slate-600 dark:hover:text-slate-300"
          >
            <span>Trace ({trace.length} steps)</span>
            <span>{traceOpen ? "▴" : "▾"}</span>
          </button>
        )}

        {typeof latencyS === "number" && latencyS > 0 && (
          <span className="font-mono">{latencyS.toFixed(2)}s</span>
        )}
      </div>

      {traceOpen && trace.length > 0 && (
        <div className="mt-2 rounded-xl border border-slate-200/80 bg-slate-50/80 px-3 py-2 text-xs dark:border-slate-800 dark:bg-slate-900/60">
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
