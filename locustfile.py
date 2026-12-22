"""Locust load-test scenario (L1) targeting local VeriRAG FastAPI in `LLM_STUB=1` mode.

Run backend in stub mode (no real LLM/Pinecone/Cohere/Tavily quota spent):
  $env:LLM_STUB='1'; $env:API_RATE_LIMIT_RPM='0'; $env:DEMO_DAILY_QUESTION_CAP='0'
  uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
Then run headless Locust benchmark:
  locust -f locustfile.py --headless -u 10 -r 2 -t 30s --host http://127.0.0.1:8000
"""

from __future__ import annotations

import itertools
from locust import HttpUser, between, task

_QUERIES = itertools.cycle(
    [
        "What is Shannon entropy?",
        "How does ML-KEM work in FIPS 203?",
        "What is Hamming distance?",
        "Explain the Kraft inequality briefly.",
        "How does RSA encryption verify signatures?",
    ]
)


class VeriRAGUser(HttpUser):
    """Simulated browser visitor hitting health, examples, sync, and SSE endpoints."""

    wait_time = between(0.2, 1.0)

    @task(2)
    def health_check(self) -> None:
        self.client.get("/api/health", name="/api/health")

    @task(2)
    def load_examples(self) -> None:
        self.client.get("/api/examples", name="/api/examples")

    @task(3)
    def ask_sync(self) -> None:
        q = next(_QUERIES)
        with self.client.post("/api/ask/sync", json={"question": q}, catch_response=True) as resp:
            if resp.status_code in (200, 429, 503):
                resp.success()

    @task(3)
    def ask_sse(self) -> None:
        q = next(_QUERIES)
        with self.client.post(
            "/api/ask",
            json={"question": q},
            stream=True,
            catch_response=True,
            name="/api/ask [SSE]",
        ) as resp:
            if resp.status_code in (200, 429, 503):
                for _chunk in resp.iter_content(chunk_size=1024):
                    pass
                resp.success()
