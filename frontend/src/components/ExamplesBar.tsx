import type { ExampleItem } from "../types";

interface Props {
  examples: ExampleItem[];
  onLoadRecorded: (example: ExampleItem) => void;
  onPrefillQuestion: (question: string) => void;
}

const FALLBACK_STARTERS = [
  "What is ML-KEM (FIPS 203)?",
  "How does NIST FIPS 204 specify ML-DSA?",
  "Why does FIPS 202 define SHAKE128 and SHAKE256?",
];

export function ExamplesBar({ examples, onLoadRecorded, onPrefillQuestion }: Props) {
  return (
    <section aria-label="Example queries" className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
      <div className="mb-2 flex items-center justify-between">
        <h2 className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
          {examples.length > 0 ? "Recorded Demo Runs (0 Quota)" : "Starter Prompts"}
        </h2>
      </div>
      <div className="flex flex-wrap gap-2">
        {examples.length > 0
          ? examples.map((ex) => (
              <button
                key={ex.id}
                type="button"
                onClick={() => onLoadRecorded(ex)}
                className="rounded-lg border border-violet-200 bg-violet-50 px-2.5 py-1.5 text-left text-xs text-violet-900 hover:bg-violet-100 dark:border-violet-900 dark:bg-violet-950/60 dark:text-violet-200 dark:hover:bg-violet-900/60"
              >
                <span className="font-semibold">Recorded:</span> {ex.question}
              </button>
            ))
          : FALLBACK_STARTERS.map((q) => (
              <button
                key={q}
                type="button"
                onClick={() => onPrefillQuestion(q)}
                className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-left text-xs text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
              >
                {q}
              </button>
            ))}
      </div>
    </section>
  );
}
