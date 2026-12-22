import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";

describe("App component", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    Element.prototype.scrollIntoView = vi.fn();
  });

  it("tracks 500-char counter, loads recorded examples, and renders answer chips", async () => {
    const fetchMock = vi.fn((url: string) => {
      if (url.endsWith("/api/info")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              knowledge_base: "open",
              namespace: "open-nist",
              retrieval_mode: "hybrid_rerank",
              max_input_chars: 500,
              snippet_max_words: 25,
              rate_limit_rpm: 10,
              daily_question_cap: 50,
              models: {},
              examples_available: true,
              stub_mode: true,
            }),
          ),
        );
      }
      if (url.endsWith("/api/examples")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              examples: [
                {
                  id: "ex-1",
                  question: "What is ML-KEM?",
                  answer: "ML-KEM is specified in FIPS 203 [1].",
                  final_status: "answered_docs",
                  source_type: "documents",
                  confidence: "high",
                  confidence_reasons: ["Grader sufficient on first pass"],
                  citations: [
                    { n: 1, chapter: "FIPS 203", page_start: 1, page_end: 1, snippet: "Module-Lattice KEM." },
                  ],
                  trace: [{ node: "guardrail", decision: "LOW", latency_ms: 1 }],
                },
              ],
            }),
          ),
        );
      }
      return Promise.reject(new Error("unexpected fetch"));
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    const input = screen.getByLabelText("Ask a question");
    fireEvent.change(input, { target: { value: "Hello" } });
    expect(screen.getByText("5 / 500")).toBeInTheDocument();

    const btn = await screen.findByText(/What is ML-KEM\?/i);
    fireEvent.click(btn);

    await waitFor(() => {
      expect(screen.getByText(/ML-KEM is specified in FIPS 203/)).toBeInTheDocument();
      expect(screen.getByText("Recorded run")).toBeInTheDocument();
      expect(screen.getByText(/high confidence/i)).toBeInTheDocument();
    });
  });

  it("shows capacity alert banner on 429 response", async () => {
    const fetchMock = vi.fn((url: string) => {
      if (url.endsWith("/api/info") || url.endsWith("/api/examples")) {
        return Promise.resolve(new Response(JSON.stringify({ examples: [] })));
      }
      if (url.endsWith("/api/ask")) {
        return Promise.resolve(
          new Response(JSON.stringify({ detail: "Rate limit exceeded." }), {
            status: 429,
            headers: { "Retry-After": "45" },
          }),
        );
      }
      return Promise.reject(new Error("unexpected fetch"));
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    fireEvent.change(screen.getByLabelText("Ask a question"), {
      target: { value: "What is FIPS 204?" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Ask VeriRAG" }));

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("Rate limit exceeded.");
    expect(alert.textContent).toContain("45s");
  });
});
