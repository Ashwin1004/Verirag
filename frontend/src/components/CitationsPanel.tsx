import { isSafeHttpUrl } from "../lib/citations";
import type { Citation } from "../types";

interface Props {
  citations: Citation[];
  activeCitation: number | null;
  onSelect: (n: number) => void;
}

export function CitationsPanel({ citations, activeCitation, onSelect }: Props) {
  if (!citations.length) return null;

  return (
    <div className="mt-4 border-t border-slate-100 pt-3 dark:border-slate-800/80">
      <div className="mb-2 flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
        <span>Sources</span>
        <span className="rounded-full bg-slate-100 px-1.5 py-0.5 text-[10px] text-slate-600 dark:bg-slate-800 dark:text-slate-300">
          {citations.length}
        </span>
      </div>
      <div className="grid gap-2.5 sm:grid-cols-2">
        {citations.map((cit) => {
          const isActive = activeCitation === cit.n;
          const isWeb = cit.source_type === "web" || Boolean(cit.url);
          const pageLabel =
            cit.page_start && cit.page_end && cit.page_end !== cit.page_start
              ? `pp. ${cit.page_start}-${cit.page_end}`
              : cit.page_start
                ? `p. ${cit.page_start}`
                : "";

          return (
            <div
              key={`${cit.n}-${cit.chunk_id ?? cit.url ?? ""}`}
              onClick={() => onSelect(cit.n)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") onSelect(cit.n);
              }}
              className={`group rounded-xl border p-3 text-xs transition-all ${
                isActive
                  ? "border-indigo-500 bg-indigo-50/70 ring-2 ring-indigo-500/20 dark:border-indigo-400 dark:bg-indigo-950/40"
                  : "border-slate-200/80 bg-slate-50/70 hover:border-slate-300 hover:bg-white dark:border-slate-800 dark:bg-slate-900/60 dark:hover:border-slate-700"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2 font-semibold text-slate-800 dark:text-slate-100">
                  <span className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-md bg-indigo-600 font-mono text-[10px] font-bold text-white">
                    {cit.n}
                  </span>
                  <span className="line-clamp-1">
                    {isWeb ? cit.title || "Web Source" : cit.chapter || cit.file_name || "Document"}
                  </span>
                </div>
                <div className="flex shrink-0 items-center gap-1">
                  {pageLabel && (
                    <span className="rounded bg-slate-200/70 px-1.5 py-0.5 font-mono text-[10px] text-slate-600 dark:bg-slate-800 dark:text-slate-400">
                      {pageLabel}
                    </span>
                  )}
                  {cit.math_heavy && (
                    <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-medium text-amber-800 dark:bg-amber-950 dark:text-amber-200">
                      math
                    </span>
                  )}
                </div>
              </div>
              {cit.snippet && (
                <p className="mt-2 border-l-2 border-indigo-400/50 pl-2.5 text-[12px] leading-relaxed text-slate-600 dark:text-slate-300">
                  {cit.snippet}
                </p>
              )}
              {isWeb && isSafeHttpUrl(cit.url) && (
                <a
                  href={cit.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="mt-2 inline-block break-all text-[11px] font-medium text-indigo-600 underline hover:text-indigo-500 dark:text-indigo-400"
                  onClick={(e) => e.stopPropagation()}
                >
                  {cit.url}
                </a>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
