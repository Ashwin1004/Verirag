import { describe, expect, it } from "vitest";
import { isSafeHttpUrl, splitTextWithCitations } from "../lib/citations";
import { parseAnswerBlocks } from "../lib/format";
import { parseSseChunks } from "../lib/sse";

describe("parseSseChunks", () => {
  it("parses complete trace, answer, and done frames while buffering remainder", () => {
    const raw =
      'event: trace\ndata: {"node":"guardrail","decision":"LOW"}\n\n' +
      'event: answer\ndata: {"answer":"Hello [1]","citations":[{"n":1}]}\n\n' +
      'event: done\ndata: {';

    const { events, remainder } = parseSseChunks(raw);
    expect(events).toHaveLength(2);
    expect(events[0].event).toBe("trace");
    expect((events[0].data as { node: string }).node).toBe("guardrail");
    expect(events[1].event).toBe("answer");
    expect(remainder).toBe("event: done\ndata: {");
  });
});

describe("splitTextWithCitations, AnswerBlock formatting & URL safety", () => {
  it("turns valid [n] references into citation chips and leaves out-of-range markers as text", () => {
    const segments = splitTextWithCitations("Entropy [1] differs from [9].", [
      { n: 1, chapter: "Ch 1" },
    ]);
    expect(segments).toEqual([
      { kind: "text", value: "Entropy " },
      { kind: "citation", n: 1, citation: { n: 1, chapter: "Ch 1" } },
      { kind: "text", value: " differs from " },
      { kind: "text", value: "[9]" },
      { kind: "text", value: "." },
    ]);
  });

  it("parses paragraphs, bullet lists, and bold inline runs safely", () => {
    const blocks = parseAnswerBlocks(
      "**Summary**\n\n- First point [1]\n- Second point",
      [{ n: 1, chapter: "Ch 1" }],
    );
    expect(blocks).toHaveLength(2);
    expect(blocks[0].kind).toBe("paragraph");
    expect(blocks[1].kind).toBe("list");
  });

  it("blocks javascript: and non-http schemes", () => {
    expect(isSafeHttpUrl("https://csrc.nist.gov/pubs/fips/203/final")).toBe(true);
    expect(isSafeHttpUrl("javascript:alert(1)")).toBe(false);
  });
});
