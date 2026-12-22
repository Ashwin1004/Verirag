import type { AskResponse, TraceEvent } from "../types";

export interface ParsedSseEvent {
  event: string;
  data: unknown;
}

export class ApiRateOrCapacityError extends Error {
  status: number;
  retryAfterSeconds?: number;

  constructor(status: number, message: string, retryAfterSeconds?: number) {
    super(message);
    this.status = status;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

/**
 * Incrementally parse buffered SSE frames separated by blank lines (`\n\n` or `\r\n\r\n`).
 * Returns parsed events plus the incomplete remainder buffer.
 */
export function parseSseChunks(buffer: string): {
  events: ParsedSseEvent[];
  remainder: string;
} {
  const normalized = buffer.replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const remainder = blocks.pop() ?? "";
  const events: ParsedSseEvent[] = [];

  for (const block of blocks) {
    const trimmed = block.trim();
    if (!trimmed) continue;
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of trimmed.split("\n")) {
      if (line.startsWith("event:")) {
        eventName = line.slice("event:".length).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice("data:".length).trim());
      }
    }
    const rawData = dataLines.join("\n");
    let parsed: unknown = rawData;
    if (rawData) {
      try {
        parsed = JSON.parse(rawData);
      } catch {
        parsed = rawData;
      }
    }
    events.push({ event: eventName, data: parsed });
  }

  return { events, remainder };
}

export interface StreamHandlers {
  onTrace: (event: TraceEvent) => void;
  onAnswer: (payload: AskResponse) => void;
  onError: (detail: string, status?: number) => void;
  onDone: () => void;
}

export async function streamQuestion(
  apiBase: string,
  question: string,
  signal: AbortSignal,
  handlers: StreamHandlers,
): Promise<void> {
  const url = `${apiBase.replace(/\/$/, "")}/api/ask`;
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
    signal,
  });

  if (!resp.ok) {
    const retryAfterRaw = resp.headers.get("Retry-After");
    const retryAfter = retryAfterRaw ? Number.parseInt(retryAfterRaw, 10) : undefined;
    let detail = `Request failed (${resp.status})`;
    try {
      const errJson = (await resp.json()) as { detail?: string };
      if (errJson?.detail) detail = errJson.detail;
    } catch {
      // ignore non-JSON body
    }
    if (resp.status === 429 || resp.status === 503) {
      throw new ApiRateOrCapacityError(resp.status, detail, retryAfter);
    }
    throw new Error(detail);
  }

  if (!resp.body) {
    throw new Error("Streaming response body missing.");
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const { events, remainder } = parseSseChunks(buffer);
    buffer = remainder;
    for (const ev of events) {
      if (ev.event === "trace" && ev.data && typeof ev.data === "object") {
        handlers.onTrace(ev.data as TraceEvent);
      } else if (ev.event === "answer" && ev.data && typeof ev.data === "object") {
        handlers.onAnswer(ev.data as AskResponse);
      } else if (ev.event === "error" && ev.data && typeof ev.data === "object") {
        const err = ev.data as { detail?: string; status?: number };
        handlers.onError(err.detail ?? "Streaming error", err.status);
      } else if (ev.event === "done") {
        handlers.onDone();
      }
    }
  }
}
