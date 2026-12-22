import { useEffect, useState } from "react";
import { isSafeHttpUrl } from "../lib/citations";
import type { Citation } from "../types";

interface Props {
  citations: Citation[];
  activeCitation: number | null;
  onSelect: (n: number) => void;
}

export function CitationsPanel({ citations, activeCitation, onSelect }: Props) {
  // Keep snippet box closed by default so answers read cleanly like ChatGPT / Perplexity.
  const [drawerOpen, setDrawerOpen] = useState(false);

  useEffect(() => {
    if (activeCitation !== null) {
      setDrawerOpen(true);
    }
  }, [activeCitation]);

  if (!citations.length) return null;

  const selected = citations.find((c) => c.n === activeCitation) ?? citations[0];

  return (
    <div className="mt-3.5">
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="mr-1 text-[11px] font-medium text-slate-400 dark:text-slate-500">
          Sources:
        </span>
        {citations.map((cit) => {
          const isActive = drawerOpen && selected?.n === cit.n;
          const isWeb = cit.source_type === "web" || Boolean(cit.url);
          const pageLabel =
            cit.page_start && cit.page_end && cit.page_end !== cit.page_start
              ? `pp.${cit.page_start}-${cit.page_end}`
              : cit.page_start
                ? `p.${cit.page_start}`
                : "";
          const shortTitle = isWeb
            ? cit.title || "Web"
            : `${cit.chapter || cit.file_name || "Doc"}${pageLabel ? ` · ${pageLabel}` : ""}`;

          return (
            <button
              key={`${cit.n}-${cit.chunk_id ?? cit.url ?? ""}`}
              type="button"
              onClick={() => {
                if (drawerOpen && selected?.n === cit.n) {
                  setDrawerOpen(false);
                } else {
                  onSelect(cit.n);
                  setDrawerOpen(true);
                }
              }}
              className={`inline-flex max-w-[260px] items-center gap-1.5 truncate rounded-full border px-2.5 py-0.5 text-[11px] transition ${
                isActive
                  ? "border-indigo-400 bg-indigo-50 text-indigo-700 dark:border-indigo-500/50 dark:bg-indigo-500/15 dark:text-indigo-200"
                  : "border-slate-200 bg-white text-slate-600 hover:border-slate-300 hover:bg-slate-50 dark:border-slate-800 dark:bg-slate-900/80 dark:text-slate-400 dark:hover:border-slate-700 dark:hover:text-slate-200"
              }`}
            >
              <span className="font-mono font-semibold text-indigo-600 dark:text-indigo-400">
                {cit.n}
              </span>
              <span className="truncate">{shortTitle}</span>
            </button>
          );
        })}
      </div>

      {drawerOpen && selected && (
        <div className="mt-2.5 rounded-xl border border-slate-200/80 bg-white p-3 text-xs shadow-sm dark:border-slate-800 dark:bg-slate-900/80">
          <div className="flex flex-wrap items-center justify-between gap-2 font-medium text-slate-800 dark:text-slate-200">
            <span>
              [{selected.n}]{" "}
              {selected.source_type === "web" || selected.url
                ? selected.title || "Web Source"
                : selected.chapter || selected.file_name || "Document"}
            </span>
            <div className="flex items-center gap-2">
              {selected.page_start ? (
                <span className="font-mono text-[11px] text-slate-500">
                  {selected.page_end && selected.page_end !== selected.page_start
                    ? `pp. ${selected.page_start}-${selected.page_end}`
                    : `p. ${selected.page_start}`}
                </span>
              ) : null}
              <button
                type="button"
                onClick={() => setDrawerOpen(false)}
                className="text-[11px] text-slate-400 hover:text-slate-600 dark:hover:text-slate-200"
              >
                Close
              </button>
            </div>
          </div>
          {selected.snippet && (
            <p className="mt-1.5 border-l-2 border-indigo-400/60 pl-2.5 leading-relaxed text-slate-600 dark:text-slate-300">
              {selected.snippet}
            </p>
          )}
          {(selected.source_type === "web" || selected.url) && isSafeHttpUrl(selected.url) && (
            <a
              href={selected.url}
              target="_blank"
              rel="noopener noreferrer"
              className="mt-1.5 inline-block break-all text-indigo-600 underline hover:text-indigo-500 dark:text-indigo-400"
            >
              {selected.url}
            </a>
          )}
        </div>
      )}
    </div>
  );
}
