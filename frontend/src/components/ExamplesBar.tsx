import type { ExampleItem } from "../types";

interface Props {
  examples: ExampleItem[];
  knowledgeBase?: string;
  onLoadRecorded: (example: ExampleItem) => void;
  onPrefillQuestion: (question: string) => void;
}

const TEXTBOOK_STARTERS = [
  "What is the definition of Shannon entropy?",
  "How does the Hamming bound constrain error-correcting codes?",
  "Explain how RSA encryption and decryption work.",
];

const OPEN_NIST_STARTERS = [
  "What is ML-KEM (NIST FIPS 203)?",
  "How does NIST FIPS 204 specify ML-DSA?",
  "Why does FIPS 202 define SHAKE128 and SHAKE256?",
];

export function ExamplesBar({
  examples,
  knowledgeBase,
  onLoadRecorded,
  onPrefillQuestion,
}: Props) {
  const starters = knowledgeBase === "open" ? OPEN_NIST_STARTERS : TEXTBOOK_STARTERS;

  return (
    <section
      aria-label="Example queries"
      className="rounded-2xl border border-slate-200/80 bg-white/80 p-3.5 shadow-sm backdrop-blur dark:border-slate-800/80 dark:bg-slate-900/70"
    >
      <div className="mb-2.5 flex items-center justify-between gap-2">
        <h2 className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
          {examples.length > 0 ? "Recorded Demo Runs (0 Quota)" : "Starter Prompts"}
        </h2>
        <span className="text-[11px] text-slate-400 dark:text-slate-500">
          {examples.length > 0 ? "Instant replay" : "Click to fill composer"}
        </span>
      </div>
      <div className="flex flex-wrap gap-2">
        {examples.length > 0
          ? examples.map((ex) => (
              <button
                key={ex.id}
                type="button"
                onClick={() => onLoadRecorded(ex)}
                className="rounded-xl border border-violet-200 bg-violet-50/80 px-3 py-1.5 text-left text-xs text-violet-900 transition hover:-translate-y-0.5 hover:bg-violet-100 dark:border-violet-500/30 dark:bg-violet-500/10 dark:text-violet-200 dark:hover:bg-violet-500/20"
              >
                <span className="font-semibold">Recorded:</span> {ex.question}
              </button>
            ))
          : starters.map((q) => (
              <button
                key={q}
                type="button"
                onClick={() => onPrefillQuestion(q)}
                className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5 text-left text-xs text-slate-700 transition hover:-translate-y-0.5 hover:border-indigo-300 hover:bg-indigo-50/50 hover:text-indigo-700 dark:border-slate-700/80 dark:bg-slate-800/80 dark:text-slate-200 dark:hover:border-indigo-500/40 dark:hover:bg-indigo-500/10 dark:hover:text-indigo-200"
              >
                {q}
              </button>
            ))}
      </div>
    </section>
  );
}
