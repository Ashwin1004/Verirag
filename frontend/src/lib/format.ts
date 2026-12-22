import type { Citation } from "../types";
import { splitTextWithCitations } from "./citations";

export type InlineRun =
  | { kind: "text"; value: string }
  | { kind: "bold"; value: string }
  | { kind: "italic"; value: string }
  | { kind: "code"; value: string }
  | { kind: "citation"; n: number; citation?: Citation };

export type AnswerBlock =
  | { kind: "heading"; level: number; runs: InlineRun[] }
  | { kind: "paragraph"; runs: InlineRun[] }
  | { kind: "list"; ordered: boolean; items: InlineRun[][] };

const INLINE_TOKEN_RE = /(\*\*[^*]+\*\*|\*[^*\n]+\*|`[^`\n]+`)/g;

function parseInlineFormatting(text: string, citations: Citation[]): InlineRun[] {
  const runs: InlineRun[] = [];
  for (const seg of splitTextWithCitations(text, citations)) {
    if (seg.kind === "citation") {
      runs.push(seg);
      continue;
    }
    let lastIdx = 0;
    for (const m of seg.value.matchAll(INLINE_TOKEN_RE)) {
      const idx = m.index ?? 0;
      if (idx > lastIdx) {
        runs.push({ kind: "text", value: seg.value.slice(lastIdx, idx) });
      }
      const token = m[0];
      if (token.startsWith("**") && token.endsWith("**")) {
        runs.push({ kind: "bold", value: token.slice(2, -2) });
      } else if (token.startsWith("`") && token.endsWith("`")) {
        runs.push({ kind: "code", value: token.slice(1, -1) });
      } else if (token.startsWith("*") && token.endsWith("*")) {
        runs.push({ kind: "italic", value: token.slice(1, -1) });
      } else {
        runs.push({ kind: "text", value: token });
      }
      lastIdx = idx + token.length;
    }
    if (lastIdx < seg.value.length) {
      runs.push({ kind: "text", value: seg.value.slice(lastIdx) });
    }
  }
  return runs;
}

const HEADING_RE = /^\s*(#{1,4})\s+(.+)$/;
const BULLET_LINE_RE = /^\s*[-*]\s+(.+)$/;
const ORDERED_LINE_RE = /^\s*\d+[.)]\s+(.+)$/;

/**
 * Parse plain-text / lightweight markdown answers into clean JSX headings, paragraphs,
 * lists, bold/italic/code runs, and `[n]` citation chips (zero HTML injection).
 */
export function parseAnswerBlocks(answer: string, citations: Citation[]): AnswerBlock[] {
  if (!answer.trim()) return [];
  const blocks: AnswerBlock[] = [];
  const lines = answer.replace(/\r\n/g, "\n").split("\n");

  let paraLines: string[] = [];
  let listItems: string[] = [];
  let listOrdered = false;

  function flushParagraph() {
    if (paraLines.length === 0) return;
    const joined = paraLines.join(" ").trim();
    if (joined) {
      blocks.push({ kind: "paragraph", runs: parseInlineFormatting(joined, citations) });
    }
    paraLines = [];
  }

  function flushList() {
    if (listItems.length === 0) return;
    blocks.push({
      kind: "list",
      ordered: listOrdered,
      items: listItems.map((item) => parseInlineFormatting(item, citations)),
    });
    listItems = [];
  }

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      flushParagraph();
      flushList();
      continue;
    }

    const headingMatch = line.match(HEADING_RE);
    const bulletMatch = line.match(BULLET_LINE_RE);
    const orderedMatch = line.match(ORDERED_LINE_RE);

    if (headingMatch) {
      flushParagraph();
      flushList();
      blocks.push({
        kind: "heading",
        level: headingMatch[1].length,
        runs: parseInlineFormatting(headingMatch[2].trim(), citations),
      });
    } else if (bulletMatch) {
      flushParagraph();
      if (listItems.length > 0 && listOrdered) flushList();
      listOrdered = false;
      listItems.push(bulletMatch[1].trim());
    } else if (orderedMatch) {
      flushParagraph();
      if (listItems.length > 0 && !listOrdered) flushList();
      listOrdered = true;
      listItems.push(orderedMatch[1].trim());
    } else {
      flushList();
      paraLines.push(trimmed);
    }
  }

  flushParagraph();
  flushList();
  return blocks;
}
