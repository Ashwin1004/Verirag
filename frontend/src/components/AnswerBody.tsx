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
            className="rounded-md bg-slate-100 px-1.5 py-0.5 font-mono text-[13px] text-indigo-700 dark:bg-slate-800/90 dark:text-indigo-300"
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
                ? `Source [${run.n}]: ${run.citation.chapter || run.citation.title}`
                : `Source [${run.n}]`
            }
            className="mx-0.5 inline-flex -translate-y-0.5 items-center justify-center rounded-full bg-indigo-500/10 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-600 transition hover:bg-indigo-500/20 dark:bg-indigo-400/15 dark:text-indigo-300 dark:hover:bg-indigo-400/30"
          >
            {run.n}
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
    <div className="space-y-3.5 text-[15px] leading-[1.7] text-slate-800 dark:text-slate-200">
      {blocks.map((block, bIdx) => {
        if (block.kind === "heading") {
          return (
            <h3 key={bIdx} className="pt-1 text-base font-semibold tracking-tight text-slate-950 dark:text-white">
              {renderRuns(block.runs, onSelectCitation)}
            </h3>
          );
        }
        if (block.kind === "paragraph") {
          return <p key={bIdx}>{renderRuns(block.runs, onSelectCitation)}</p>;
        }
        if (block.ordered) {
          return (
            <ol key={bIdx} className="list-decimal space-y-2 pl-5 marker:font-medium marker:text-slate-400">
              {block.items.map((itemRuns, iIdx) => (
                <li key={iIdx}>{renderRuns(itemRuns, onSelectCitation)}</li>
              ))}
            </ol>
          );
        }
        return (
          <ul key={bIdx} className="list-disc space-y-2 pl-5 marker:text-slate-400">
            {block.items.map((itemRuns, iIdx) => (
              <li key={iIdx}>{renderRuns(itemRuns, onSelectCitation)}</li>
            ))}
          </ul>
        );
      })}
    </div>
  );
}
