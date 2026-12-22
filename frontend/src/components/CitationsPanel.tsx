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
    <div className="mt-3 space-y-2">
      <div className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
        Sources ({citations.length})
      </div>
      <div className="grid gap-2 sm:grid-cols-2">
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
              className={`cursor-pointer rounded-lg border p-2.5 text-xs transition ${
                isActive
                  ? "border-indigo-500 bg-indigo-50/70 dark:border-indigo-400 dark:bg-indigo-950/40"
                  : "border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900"
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-1">
                <span className="font-semibold text-indigo-700 dark:text-indigo-300">
                  [{cit.n}]{" "}
                  {isWeb
                    ? cit.title || "Web Source"
                    : `${cit.chapter || cit.file_name || "Document"}${pageLabel ? ` (${pageLabel})` : ""}`}
                </span>
                {cit.math_heavy && (
                  <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-medium text-amber-800 dark:bg-amber-950 dark:text-amber-200">
                    math-heavy
                  </span>
                )}
              </div>
              {cit.snippet && (
                <p className="mt-1 text-slate-600 dark:text-slate-300">{cit.snippet}</p>
              )}
              {isWeb && isSafeHttpUrl(cit.url) && (
                <a
                  href={cit.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="mt-1 inline-block break-all text-indigo-600 underline hover:text-indigo-500 dark:text-indigo-400"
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
