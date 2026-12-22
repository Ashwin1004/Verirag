interface Props {
  finalStatus: string;
  confidence?: string | null;
  confidenceReasons?: string[];
  guardRisk?: string;
  hardenedMode?: boolean;
  recordedRun?: boolean;
  latencyS?: number;
}

const STATUS_META: Record<string, { label: string; style: string }> = {
  answered_docs: {
    label: "answered_docs",
    style:
      "border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-500/30 dark:bg-emerald-500/15 dark:text-emerald-300",
  },
  answered_web: {
    label: "answered_web",
    style:
      "border-sky-200 bg-sky-50 text-sky-700 dark:border-sky-500/30 dark:bg-sky-500/15 dark:text-sky-300",
  },
  answered_direct: {
    label: "answered_direct",
    style:
      "border-indigo-200 bg-indigo-50 text-indigo-700 dark:border-indigo-500/30 dark:bg-indigo-500/15 dark:text-indigo-300",
  },
  refused: {
    label: "refused",
    style:
      "border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-500/30 dark:bg-amber-500/15 dark:text-amber-300",
  },
  blocked: {
    label: "blocked",
    style:
      "border-rose-200 bg-rose-50 text-rose-700 dark:border-rose-500/30 dark:bg-rose-500/15 dark:text-rose-300",
  },
};

const CONFIDENCE_STYLES: Record<string, string> = {
  high: "border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-500/30 dark:bg-emerald-500/15 dark:text-emerald-300",
  medium:
    "border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-500/30 dark:bg-amber-500/15 dark:text-amber-300",
  low: "border-rose-200 bg-rose-50 text-rose-700 dark:border-rose-500/30 dark:bg-rose-500/15 dark:text-rose-300",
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
  const statusInfo = STATUS_META[finalStatus] ?? {
    label: finalStatus,
    style: "border-slate-200 bg-slate-100 text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300",
  };
  const reasons = confidenceReasons && confidenceReasons.length > 0 ? confidenceReasons : [];
  const tooltip = reasons.length > 0 ? reasons.join(" • ") : "Deterministic reliability confidence";

  return (
    <div className="flex flex-wrap items-center gap-2 text-[11px]">
      <span className={`inline-flex items-center rounded-full border px-2.5 py-0.5 font-semibold ${statusInfo.style}`}>
        {statusInfo.label}
      </span>

      {confidence && (
        <span
          title={tooltip}
          tabIndex={0}
          aria-label={`Confidence: ${confidence}. ${tooltip}`}
          className={`group relative inline-flex cursor-help items-center gap-1 rounded-full border px-2.5 py-0.5 font-semibold ${
            CONFIDENCE_STYLES[confidence] ??
            "border-slate-200 bg-slate-100 text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
          }`}
        >
          <span>confidence: {confidence}</span>
          {reasons.length > 0 && (
            <span className="pointer-events-none invisible absolute left-0 top-full z-30 mt-1.5 w-72 rounded-xl border border-slate-200 bg-white/95 p-3 text-left text-[11px] font-normal text-slate-700 shadow-xl backdrop-blur group-hover:visible group-focus:visible dark:border-slate-700 dark:bg-slate-900/95 dark:text-slate-200">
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
        <span className="inline-flex items-center rounded-full border border-orange-200 bg-orange-50 px-2.5 py-0.5 font-semibold text-orange-800 dark:border-orange-500/30 dark:bg-orange-500/15 dark:text-orange-300">
          hardened ({guardRisk})
        </span>
      )}

      {recordedRun && (
        <span className="inline-flex items-center rounded-full border border-violet-200 bg-violet-50 px-2.5 py-0.5 font-semibold text-violet-800 dark:border-violet-500/30 dark:bg-violet-500/15 dark:text-violet-300">
          Recorded run
        </span>
      )}

      {typeof latencyS === "number" && latencyS > 0 && (
        <span className="ml-auto font-mono text-[11px] text-slate-400 dark:text-slate-500">
          {latencyS.toFixed(2)}s
        </span>
      )}
    </div>
  );
}
