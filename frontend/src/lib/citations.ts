import type { Citation } from "../types";

export type AnswerSegment =
  | { kind: "text"; value: string }
  | { kind: "citation"; n: number; citation?: Citation };

const CITATION_RE = /\[(\d+)\]/g;

/**
 * Split a plain-text answer into plain text runs and clickable [n] citation chips.
 * Never outputs raw HTML; only valid 1-based citation numbers present in `citations` link interactively.
 */
export function splitTextWithCitations(
  answer: string,
  citations: Citation[],
): AnswerSegment[] {
  if (!answer) return [];
  const byNumber = new Map<number, Citation>();
  for (const c of citations) {
    byNumber.set(c.n, c);
  }

  const segments: AnswerSegment[] = [];
  let lastIndex = 0;
  for (const match of answer.matchAll(CITATION_RE)) {
    const idx = match.index ?? 0;
    if (idx > lastIndex) {
      segments.push({ kind: "text", value: answer.slice(lastIndex, idx) });
    }
    const n = Number.parseInt(match[1], 10);
    const matched = byNumber.get(n);
    if (matched) {
      segments.push({ kind: "citation", n, citation: matched });
    } else {
      segments.push({ kind: "text", value: match[0] });
    }
    lastIndex = idx + match[0].length;
  }
  if (lastIndex < answer.length) {
    segments.push({ kind: "text", value: answer.slice(lastIndex) });
  }
  return segments;
}

/** Validate external URL scheme before rendering clickable links from citations. */
export function isSafeHttpUrl(url?: string): boolean {
  if (!url) return false;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:";
  } catch {
    return false;
  }
}
