"""Verify API connectivity and credentials for all external VeriRAG services."""

from __future__ import annotations

import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import Settings, get_settings  # noqa: E402

console = Console()


def _sanitize_error(err: Exception, settings: Settings) -> str:
    """Return a concise error string with any secret values redacted."""
    msg = f"{type(err).__name__}: {err}"
    secrets = [
        settings.GROQ_API_KEY,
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


def check_groq(settings: Settings) -> tuple[bool, str, dict[str, list[str]]]:
    """Run Groq model listing and a tiny chat completion."""
    if not settings.GROQ_API_KEY.strip():
        return False, "GROQ_API_KEY is missing in .env", {"gpt-oss": [], "llama": []}

    from groq import Groq

    client = Groq(api_key=settings.GROQ_API_KEY)
    models_resp = client.models.list()
    model_ids = sorted(m.id for m in models_resp.data if getattr(m, "id", None))
    gpt_oss_models = [m for m in model_ids if "gpt-oss" in m.lower()]
    llama_models = [m for m in model_ids if "llama" in m.lower()]

    chat_model = settings.PIPELINE_MODEL
    if model_ids and chat_model not in model_ids:
        fallback = gpt_oss_models or llama_models or model_ids
        chat_model = fallback[0]

    resp = client.chat.completions.create(
        model=chat_model,
        messages=[{"role": "user", "content": "Reply with only OK."}],
        max_tokens=8,
        temperature=0,
    )
    reply = (resp.choices[0].message.content or "").strip()
    return (
        True,
        f"Chat OK via '{chat_model}' (reply='{reply[:20]}', {len(model_ids)} models listed)",
        {"gpt-oss": gpt_oss_models, "llama": llama_models},
    )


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
    settings = get_settings()

    results: list[tuple[str, bool, str]] = []
    groq_models: dict[str, list[str]] = {"gpt-oss": [], "llama": []}

    try:
        ok, reason, groq_models = check_groq(settings)
        results.append(("Groq", ok, reason))
    except Exception as exc:
        results.append(("Groq", False, _sanitize_error(exc, settings)))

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

    if groq_models["gpt-oss"] or groq_models["llama"]:
        console.print("\n[bold]Available Groq Model IDs:[/bold]")
        console.print(f"  gpt-oss: {groq_models['gpt-oss'] or ['(none found)']}")
        console.print(f"  llama:   {groq_models['llama'] or ['(none found)']}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
