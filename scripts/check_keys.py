"""Verify API connectivity and credentials for all external VeriRAG services."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import Settings, get_settings, parse_model_spec  # noqa: E402

console = Console()


def _sanitize_error(err: Exception, settings: Settings) -> str:
    """Return a concise error string with any secret values redacted."""
    msg = f"{type(err).__name__}: {err}"
    secrets = [
        settings.GROQ_API_KEY,
        settings.GEMINI_API_KEY,
        settings.PINECONE_API_KEY,
        settings.TAVILY_API_KEY,
        settings.COHERE_API_KEY,
        settings.LANGFUSE_PUBLIC_KEY,
        settings.LANGFUSE_SECRET_KEY,
    ]
    for secret in secrets:
        if secret and secret in msg:
            msg = msg.replace(secret, "***REDACTED***")
    return msg.splitlines()[0][:180]


def check_groq(settings: Settings) -> tuple[bool, str, list[str]]:
    """Run Groq model listing and a tiny chat completion."""
    if not settings.GROQ_API_KEY.strip():
        return False, "GROQ_API_KEY is missing in .env", []

    from groq import Groq

    client = Groq(api_key=settings.GROQ_API_KEY)
    models_resp = client.models.list()
    model_ids = sorted(m.id for m in models_resp.data if getattr(m, "id", None))

    _, chat_model = parse_model_spec(settings.PIPELINE_MODEL)
    if parse_model_spec(settings.PIPELINE_MODEL)[0] != "groq" or (model_ids and chat_model not in model_ids):
        preferred = [m for m in model_ids if "gpt-oss" in m.lower() or "llama" in m.lower()]
        chat_model = (preferred or model_ids)[0]

    kwargs: dict[str, object] = {
        "model": chat_model,
        "messages": [{"role": "user", "content": "Reply with: VeriRAG Groq check successful."}],
        "max_completion_tokens": 512,
        "temperature": 0,
    }
    if "gpt-oss" in chat_model.lower():
        kwargs["reasoning_effort"] = settings.PIPELINE_REASONING_EFFORT

    resp = client.chat.completions.create(**kwargs)
    reply = (resp.choices[0].message.content or "").strip()
    if not reply:
        return (
            False,
            f"Empty reply from '{chat_model}' (finish_reason={resp.choices[0].finish_reason})",
            model_ids,
        )
    return (
        True,
        f"Chat OK via '{chat_model}' (reply='{reply[:40]}', {len(model_ids)} models listed)",
        model_ids,
    )


def _strip_reasoning(text: str) -> str:
    """Strip any <think>...</think> reasoning blocks and surrounding code fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def check_groq_judge(settings: Settings) -> tuple[bool, str, dict[str, str]]:
    """Run a strict-JSON smoke test on JUDGE_MODEL (when Groq) and capture rate-limit headers."""
    j_provider, j_model = parse_model_spec(settings.JUDGE_MODEL)
    if j_provider != "groq":
        return True, f"Skipped Groq judge (JUDGE_MODEL={settings.JUDGE_MODEL})", {}
    if not settings.GROQ_API_KEY.strip():
        return False, "GROQ_API_KEY is missing in .env", {}

    from groq import Groq

    client = Groq(api_key=settings.GROQ_API_KEY)
    kwargs: dict[str, object] = {
        "model": j_model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an evaluation judge. Respond ONLY with a valid JSON object "
                    'matching {"verdict": <0 or 1>, "reason": "<one short sentence>"}.'
                ),
            },
            {
                "role": "user",
                "content": (
                    "Question: What is the capital of France?\n"
                    "Reference Answer: Paris.\n"
                    "Candidate Answer: Lyon.\n"
                    "Output verdict 1 if correct, 0 if incorrect."
                ),
            },
        ],
        "max_completion_tokens": settings.JUDGE_MAX_COMPLETION_TOKENS,
        "temperature": 0,
        "reasoning_effort": settings.JUDGE_REASONING_EFFORT,
        "response_format": {"type": "json_object"},
    }
    if settings.JUDGE_REASONING_EFFORT != "none":
        kwargs["reasoning_format"] = "hidden"

    raw = client.chat.completions.with_raw_response.create(**kwargs)
    headers = {
        k.lower(): v
        for k, v in raw.headers.items()
        if k.lower().startswith("x-ratelimit-")
    }
    completion = raw.parse()
    raw_content = completion.choices[0].message.content or ""
    cleaned = _strip_reasoning(raw_content)
    if not cleaned:
        return (
            False,
            f"Empty reply from '{settings.JUDGE_MODEL}' (finish_reason={completion.choices[0].finish_reason})",
            headers,
        )

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict) or "verdict" not in parsed or "reason" not in parsed:
        return False, f"Unexpected JSON keys from '{settings.JUDGE_MODEL}': {cleaned[:80]}", headers

    return (
        True,
        f"JSON OK via '{j_model}' (verdict={parsed['verdict']}, reason='{str(parsed['reason'])[:50]}')",
        headers,
    )


def check_gemini(settings: Settings) -> tuple[bool, str, list[str]]:
    """List Gemini text-generation models and run one tiny real generate_content call."""
    if not settings.GEMINI_API_KEY.strip():
        return False, "GEMINI_API_KEY is missing in .env", []

    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types

    client = genai.Client(api_key=settings.GEMINI_API_KEY)
    text_models: list[str] = []
    for m in client.models.list():
        actions = [a.lower() for a in (getattr(m, "supported_actions", None) or [])]
        if actions and "generatecontent" not in actions:
            continue
        name = str(getattr(m, "name", "") or "")
        if name.startswith("models/"):
            name = name.split("/", 1)[1]
        low = name.lower()
        if name and not any(x in low for x in ("embedding", "imagen", "veo", "tts", "audio", "robotics", "computer-use")):
            text_models.append(name)
    text_models = sorted(set(text_models))

    j_provider, j_model = parse_model_spec(settings.JUDGE_MODEL)
    candidates: list[str] = []
    if j_provider == "gemini" and j_model:
        candidates.append(j_model)
    # Prefer current-generation Flash / Flash-Lite / Gemma models (avoid probing deprecated 2.5 first)
    for pref in (
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemma-4-31b-it",
        "gemini-2.5-flash-lite",
    ):
        if pref in text_models and pref not in candidates:
            candidates.append(pref)
    for m in text_models:
        if "flash" in m.lower() and m not in candidates:
            candidates.append(m)
    if not candidates and text_models:
        candidates.append(text_models[0])

    errors_seen: list[str] = []
    for probe_model in candidates[:5]:
        try:
            resp = client.models.generate_content(
                model=probe_model,
                contents="Reply with: VeriRAG Gemini check successful.",
                config=types.GenerateContentConfig(temperature=0, max_output_tokens=512),
            )
            reply = _strip_reasoning(str(getattr(resp, "text", None) or ""))
            if reply:
                return (
                    True,
                    f"Chat OK via '{probe_model}' (reply='{reply[:40]}', {len(text_models)} text-gen models)",
                    text_models,
                )
            errors_seen.append(f"{probe_model}: empty reply")
        except genai_errors.APIError as exc:
            code = getattr(exc, "code", None)
            errors_seen.append(f"{probe_model}: {code}")
            if code in (404, 429):
                continue
            return False, _sanitize_error(exc, settings), text_models
        except Exception as exc:
            return False, _sanitize_error(exc, settings), text_models

    return False, f"Failed probes ({'; '.join(errors_seen)})", text_models


def check_pinecone(settings: Settings) -> tuple[bool, str]:
    """List Pinecone indexes to verify API key connectivity."""
    if not settings.PINECONE_API_KEY.strip():
        return False, "PINECONE_API_KEY is missing in .env"

    from pinecone import Pinecone

    pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    indexes = list(pc.list_indexes())
    names = [getattr(idx, "name", str(idx)) for idx in indexes]
    target = settings.PINECONE_INDEX.strip()
    if target:
        status = "exists" if target in names else "not created yet"
        return True, f"Listed {len(names)} index(es); target '{target}' ({status})"
    return True, f"Listed {len(names)} index(es) (PINECONE_INDEX is empty in .env)"


def check_tavily(settings: Settings) -> tuple[bool, str]:
    """Run a 1-result Tavily web search."""
    if not settings.TAVILY_API_KEY.strip():
        return False, "TAVILY_API_KEY is missing in .env"

    from tavily import TavilyClient

    client = TavilyClient(api_key=settings.TAVILY_API_KEY)
    resp = client.search(query="Python programming language", max_results=1)
    results = resp.get("results", [])
    return True, f"Search OK ({len(results)} result returned)"


def check_cohere(settings: Settings) -> tuple[bool, str]:
    """Run a tiny Cohere rerank call with 2 dummy documents."""
    if not settings.COHERE_API_KEY.strip():
        return False, "COHERE_API_KEY is missing in .env"

    import cohere

    co = cohere.ClientV2(api_key=settings.COHERE_API_KEY)
    docs = [
        "Paris is the capital of France.",
        "Berlin is the capital of Germany.",
    ]
    resp = co.rerank(
        model=settings.COHERE_RERANK_MODEL,
        query="What is the capital of France?",
        documents=docs,
        top_n=2,
    )
    top = resp.results[0]
    return (
        True,
        f"Rerank OK via '{settings.COHERE_RERANK_MODEL}' (top_idx={top.index}, score={top.relevance_score:.3f})",
    )


def check_langfuse(settings: Settings) -> tuple[bool, str]:
    """Verify Langfuse credentials via auth_check()."""
    if not settings.LANGFUSE_PUBLIC_KEY.strip() or not settings.LANGFUSE_SECRET_KEY.strip():
        return False, "LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY is missing in .env"

    from langfuse import Langfuse

    client = Langfuse(
        public_key=settings.LANGFUSE_PUBLIC_KEY,
        secret_key=settings.LANGFUSE_SECRET_KEY,
        host=settings.LANGFUSE_HOST,
    )
    ok = bool(client.auth_check())
    if not ok:
        return False, f"auth_check() returned False for host {settings.LANGFUSE_HOST}"
    return True, f"auth_check() OK ({settings.LANGFUSE_HOST})"


def main() -> int:
    """Execute health checks for all external services and print summary."""
    import argparse

    parser = argparse.ArgumentParser(description="Verify external VeriRAG service credentials")
    parser.add_argument("--gemini-only", action="store_true", help="Only run the Gemini check")
    args = parser.parse_args()

    settings = get_settings()

    results: list[tuple[str, bool, str]] = []
    groq_models: list[str] = []
    gemini_models: list[str] = []
    judge_headers: dict[str, str] = {}

    if not args.gemini_only:
        try:
            ok, reason, groq_models = check_groq(settings)
            results.append(("Groq (Pipeline)", ok, reason))
        except Exception as exc:
            results.append(("Groq (Pipeline)", False, _sanitize_error(exc, settings)))

        try:
            ok, reason, judge_headers = check_groq_judge(settings)
            results.append(("Groq (Judge)", ok, reason))
        except Exception as exc:
            results.append(("Groq (Judge)", False, _sanitize_error(exc, settings)))

    try:
        ok, reason, gemini_models = check_gemini(settings)
        results.append(("Gemini", ok, reason))
    except Exception as exc:
        results.append(("Gemini", False, _sanitize_error(exc, settings)))

    if not args.gemini_only:
        checks = [
            ("Pinecone", check_pinecone),
            ("Tavily", check_tavily),
            ("Cohere", check_cohere),
            ("Langfuse", check_langfuse),
        ]
        for name, fn in checks:
            try:
                ok, reason = fn(settings)
                results.append((name, ok, reason))
            except Exception as exc:
                results.append((name, False, _sanitize_error(exc, settings)))

    table = Table(title="VeriRAG Service Connectivity Check")
    table.add_column("Service", style="bold")
    table.add_column("Status")
    table.add_column("Details")

    all_passed = True
    for service, ok, reason in results:
        status = "[green]PASS[/green]" if ok else "[red]FAIL[/red]"
        if not ok:
            all_passed = False
        table.add_row(service, status, reason)

    console.print(table)

    if judge_headers:
        console.print(f"\n[bold]Rate-Limit Headers for {settings.JUDGE_MODEL}:[/bold]")
        for k in sorted(judge_headers):
            console.print(f"  {k}: {judge_headers[k]}")

    if groq_models:
        console.print(f"\n[bold]All Available Groq Model IDs ({len(groq_models)}):[/bold]")
        for model_id in groq_models:
            console.print(f"  - {model_id}")

    if gemini_models:
        console.print(f"\n[bold]Available Gemini Text-Generation Model IDs ({len(gemini_models)}):[/bold]")
        for model_id in gemini_models:
            console.print(f"  - {model_id}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
