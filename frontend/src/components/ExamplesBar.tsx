import type { ExampleItem } from "../types";

interface Props {
  examples: ExampleItem[];
  knowledgeBase?: string;
  onLoadRecorded: (example: ExampleItem) => void;
  onAskQuestion: (question: string) => void;
}

const TEXTBOOK_CARDS = [
  {
    title: "Shannon Entropy",
    prompt: "What is the definition of Shannon entropy?",
  },
  {
    title: "Hamming Bound",
    prompt: "How does the Hamming bound constrain error-correcting codes?",
  },
  {
    title: "RSA Algorithm",
    prompt: "Explain how RSA encryption and decryption work.",
  },
  {
    title: "Kraft Inequality",
    prompt: "What does the Kraft inequality state for prefix codes?",
  },
];

const OPEN_NIST_CARDS = [
  {
    title: "ML-KEM (FIPS 203)",
    prompt: "What is ML-KEM (NIST FIPS 203)?",
  },
  {
    title: "ML-DSA (FIPS 204)",
    prompt: "How does NIST FIPS 204 specify ML-DSA?",
  },
  {
    title: "SLH-DSA (FIPS 205)",
    prompt: "What makes NIST FIPS 205 SLH-DSA stateless?",
  },
  {
    title: "SHAKE XOF (FIPS 202)",
    prompt: "Why does FIPS 202 define SHAKE128 and SHAKE256?",
  },
];

export function ExamplesBar({
  examples,
  knowledgeBase,
  onLoadRecorded,
  onAskQuestion,
}: Props) {
  const cards = knowledgeBase === "open" ? OPEN_NIST_CARDS : TEXTBOOK_CARDS;

  if (examples.length > 0) {
    return (
      <div className="grid gap-2.5 sm:grid-cols-2">
        {examples.map((ex) => (
          <button
            key={ex.id}
            type="button"
            onClick={() => onLoadRecorded(ex)}
            className="group rounded-2xl border border-slate-200 bg-white p-3.5 text-left transition hover:border-indigo-300 hover:shadow-sm dark:border-slate-800 dark:bg-slate-900/70 dark:hover:border-indigo-500/40"
          >
            <div className="text-[11px] font-semibold uppercase tracking-wider text-violet-600 dark:text-violet-400">
              Recorded Demo Run
            </div>
            <div className="mt-1 text-xs font-medium text-slate-800 group-hover:text-indigo-600 dark:text-slate-200 dark:group-hover:text-indigo-300">
              {ex.question}
            </div>
          </button>
        ))}
      </div>
    );
  }

  return (
    <div className="grid gap-2.5 sm:grid-cols-2">
      {cards.map((card) => (
        <button
          key={card.title}
          type="button"
          onClick={() => onAskQuestion(card.prompt)}
          className="group rounded-2xl border border-slate-200 bg-white p-3.5 text-left transition hover:-translate-y-0.5 hover:border-indigo-300 hover:shadow-sm dark:border-slate-800 dark:bg-slate-900/70 dark:hover:border-indigo-500/40"
        >
          <div className="text-xs font-semibold text-slate-900 group-hover:text-indigo-600 dark:text-slate-100 dark:group-hover:text-indigo-300">
            {card.title}
          </div>
          <div className="mt-1 line-clamp-2 text-xs text-slate-500 dark:text-slate-400">
            {card.prompt}
          </div>
        </button>
      ))}
    </div>
  );
}
