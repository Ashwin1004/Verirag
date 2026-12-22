interface Props {
  finalStatus: string;
  confidence?: string | null;
  confidenceReasons?: string[];
  guardRisk?: string;
  hardenedMode?: boolean;
  recordedRun?: boolean;
  latencyS?: number;
}

const STATUS_STYLES: Record<string, string> = {
  answered_docs: "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-200",
  answered_web: "bg-sky-100 text-sky-800 dark:bg-sky-950 dark:text-sky-200",
  answered_direct: "bg-slate-200 text-slate-800 dark:bg-slate-800 dark:text-slate-200",
  refused: "bg-amber-100 text-amber-900 dark:bg-amber-950 dark:text-amber-200",
  blocked: "bg-rose-100 text-rose-800 dark:bg-rose-950 dark:text-rose-200",
};

const CONFIDENCE_STYLES: Record<string, string> = {
  high: "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-200",
  medium: "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-200",
  low: "bg-rose-100 text-rose-800 dark:bg-rose-950 dark:text-rose-200",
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
  const tooltip =
    confidenceReasons && confidenceReasons.length > 0
      ? confidenceReasons.join(" | ")
      : "Deterministic reliability confidence";

  return (
    <div className="flex flex-wrap items-center gap-2 text-xs">
      <span
        className={`rounded-full px-2.5 py-0.5 font-medium ${
          STATUS_STYLES[finalStatus] ?? "bg-slate-200 text-slate-800 dark:bg-slate-800 dark:text-slate-200"
        }`}
      >
        {finalStatus}
      </span>
      {confidence && (
        <span
          title={tooltip}
          tabIndex={0}
          aria-label={`Confidence: ${confidence}. ${tooltip}`}
          className={`group relative cursor-help rounded-full px-2.5 py-0.5 font-medium ${
            CONFIDENCE_STYLES[confidence] ?? "bg-slate-200 text-slate-700"
          }`}
        >
          confidence: {confidence}
          <span className="pointer-events-none invisible absolute left-0 top-full z-20 mt-1 w-64 rounded-md border border-slate-300 bg-white p-2 text-[11px] font-normal text-slate-700 shadow-lg group-hover:visible group-focus:visible dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200">
            {tooltip}
          </span>
        </span>
      )}
      {hardenedMode && (
        <span className="rounded-full bg-orange-100 px-2 py-0.5 font-medium text-orange-800 dark:bg-orange-950 dark:text-orange-200">
          hardened ({guardRisk})
        </span>
      )}
      {recordedRun && (
        <span className="rounded-full bg-violet-100 px-2 py-0.5 font-medium text-violet-800 dark:bg-violet-950 dark:text-violet-200">
          Recorded run
        </span>
      )}
      {typeof latencyS === "number" && latencyS > 0 && (
        <span className="text-slate-500 dark:text-slate-400">{latencyS.toFixed(2)}s</span>
      )}
    </div>
  );
}
