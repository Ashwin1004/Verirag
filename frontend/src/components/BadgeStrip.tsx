interface Props {
  finalStatus: string;
  confidence?: string | null;
  confidenceReasons?: string[];
  guardRisk?: string;
  hardenedMode?: boolean;
  recordedRun?: boolean;
  latencyS?: number;
}

const STATUS_LABELS: Record<string, string> = {
  answered_docs: "Grounded in docs",
  answered_web: "Grounded in web",
  answered_direct: "Direct reply",
  refused: "Refused",
  blocked: "Blocked by guard",
};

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
}: Props) {
  const reasons = confidenceReasons && confidenceReasons.length > 0 ? confidenceReasons : [];
  const tooltip = reasons.length > 0 ? reasons.join(" • ") : "Deterministic reliability score";

  return (
    <div className="mt-3 flex flex-wrap items-center gap-3 text-[11px] text-slate-500 dark:text-slate-400">
      <span className="font-medium text-slate-600 dark:text-slate-300">
        {STATUS_LABELS[finalStatus] ?? finalStatus}
      </span>

      {confidence && (
        <span
          title={tooltip}
          tabIndex={0}
          aria-label={`Confidence: ${confidence}. ${tooltip}`}
          className="group relative inline-flex cursor-help items-center gap-1.5 rounded-full border border-slate-200 bg-white px-2.5 py-0.5 font-medium text-slate-700 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300"
        >
          <span className={`h-1.5 w-1.5 rounded-full ${CONFIDENCE_DOT[confidence] ?? "bg-slate-400"}`} />
          <span>{confidence} confidence</span>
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

      {hardenedMode && (
        <span className="rounded-full border border-orange-200 bg-orange-50 px-2 py-0.5 font-medium text-orange-700 dark:border-orange-500/30 dark:bg-orange-500/15 dark:text-orange-300">
          hardened ({guardRisk})
        </span>
      )}

      {recordedRun && (
        <span className="rounded-full border border-violet-200 bg-violet-50 px-2 py-0.5 font-medium text-violet-700 dark:border-violet-500/30 dark:bg-violet-500/15 dark:text-violet-300">
          Recorded run
        </span>
      )}

      {typeof latencyS === "number" && latencyS > 0 && (
        <span className="font-mono text-slate-400 dark:text-slate-500">{latencyS.toFixed(2)}s</span>
      )}
    </div>
  );
}
