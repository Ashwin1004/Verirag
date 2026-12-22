import { Fragment } from "react";
import { parseAnswerBlocks, type InlineRun } from "../lib/format";
import type { Citation } from "../types";

interface Props {
  answer: string;
  citations: Citation[];
  onSelectCitation: (n: number) => void;
}

function renderRuns(runs: InlineRun[], onSelectCitation: (n: number) => void) {
  return runs.map((run, idx) => {
    switch (run.kind) {
      case "bold":
        return (
          <strong key={idx} className="font-semibold text-slate-950 dark:text-white">
            {run.value}
          </strong>
        );
      case "italic":
        return (
          <em key={idx} className="italic text-slate-700 dark:text-slate-300">
            {run.value}
          </em>
        );
      case "code":
        return (
          <code
            key={idx}
            className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[12px] text-indigo-700 dark:bg-slate-800 dark:text-indigo-300"
          >
            {run.value}
          </code>
        );
      case "citation":
        return (
          <button
            key={idx}
            type="button"
            onClick={() => onSelectCitation(run.n)}
            title={
              run.citation?.chapter || run.citation?.title
                ? `Jump to source [${run.n}]: ${run.citation.chapter || run.citation.title}`
                : `Jump to source [${run.n}]`
            }
            className="mx-0.5 inline-flex -translate-y-0.5 items-center rounded-md border border-indigo-200 bg-indigo-50 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-700 transition hover:border-indigo-400 hover:bg-indigo-100 dark:border-indigo-500/40 dark:bg-indigo-500/15 dark:text-indigo-300 dark:hover:bg-indigo-500/30"
          >
            [{run.n}]
          </button>
        );
      default:
        return <Fragment key={idx}>{run.value}</Fragment>;
    }
  });
}

export function AnswerBody({ answer, citations, onSelectCitation }: Props) {
  const blocks = parseAnswerBlocks(answer, citations);
  return (
    <div className="space-y-3 text-[15px] leading-7 text-slate-700 dark:text-slate-200">
      {blocks.map((block, bIdx) =>
        block.kind === "paragraph" ? (
          <p key={bIdx}>{renderRuns(block.runs, onSelectCitation)}</p>
        ) : block.ordered ? (
          <ol key={bIdx} className="list-decimal space-y-1.5 pl-5 marker:font-semibold marker:text-indigo-500">
            {block.items.map((itemRuns, iIdx) => (
              <li key={iIdx}>{renderRuns(itemRuns, onSelectCitation)}</li>
            ))}
          </ol>
        ) : (
          <ul key={bIdx} className="list-disc space-y-1.5 pl-5 marker:text-indigo-500">
            {block.items.map((itemRuns, iIdx) => (
              <li key={iIdx}>{renderRuns(itemRuns, onSelectCitation)}</li>
            ))}
          </ul>
        ),
      )}
    </div>
  );
}
