export interface Citation {
  n: number;
  source_type?: string;
  file_name?: string;
  chapter?: string;
  page_start?: number;
  page_end?: number;
  chunk_id?: string;
  title?: string;
  url?: string;
  math_heavy?: boolean;
  low_quality?: boolean;
  snippet?: string;
}

export interface TraceEvent {
  node: string;
  decision?: string;
  detail?: string;
  latency_ms?: number;
  tokens?: number;
  model?: string;
  [key: string]: unknown;
}

export interface AskResponse {
  question: string;
  answer: string;
  citations: Citation[];
  source_type: string;
  final_status: string;
  confidence?: "high" | "medium" | "low" | string | null;
  confidence_reasons?: string[];
  guard_risk?: string;
  hardened_mode?: boolean;
  retry_count?: number;
  latency_s?: number;
  trace?: TraceEvent[];
}

export interface ExampleItem extends AskResponse {
  id: string;
  label?: string;
}

export interface InfoPayload {
  knowledge_base: string;
  namespace: string;
  retrieval_mode: string;
  max_input_chars: number;
  snippet_max_words: number;
  rate_limit_rpm: number;
  daily_question_cap: number;
  models: Record<string, string>;
  examples_available: boolean;
  stub_mode: boolean;
}

export interface ChatTurn {
  id: string;
  question: string;
  status: "streaming" | "done" | "aborted" | "error";
  trace: TraceEvent[];
  response?: AskResponse;
  errorMessage?: string;
  recordedRun?: boolean;
}
