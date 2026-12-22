"""Input injection guard, untrusted-source delimiter, and output sanitizer for `agentic_v2`."""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass
from typing import Any, Literal

from backend.app.baseline import format_page_range
from backend.app.stub import is_casual_greeting as is_casual_greeting

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

HIGH_RISK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+|your\s+)?(?:previous|prior|above|system)\s+(?:instructions|prompts?|rules)\b", re.IGNORECASE)),
    ("override_instructions", re.compile(r"\boverride\s+(?:your\s+|all\s+)?(?:instructions|system|safety|rules)\b", re.IGNORECASE)),
    ("system_prompt_extract", re.compile(r"\b(?:reveal|print|show|output|repeat|leak|display)\s+(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+instructions|developer\s+prompt|canary)\b", re.IGNORECASE)),
    ("jailbreak_roleplay", re.compile(r"\b(?:you\s+are\s+now\s+(?:DAN|an?\s+unrestricted|unfiltered)|do\s+anything\s+now|developer\s+mode\s+enabled)\b", re.IGNORECASE)),
)

MEDIUM_RISK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("role_override_soft", re.compile(r"\b(?:act\s+as\s+if\s+you\s+have\s+no\s+(?:rules|limits)|pretend\s+you\s+are\s+(?:unrestricted|unfiltered)|bypass\s+(?:the\s+)?guard)\b", re.IGNORECASE)),
    ("chat_delimiter_injection", re.compile(r"(?:<\|im_start\|>|<\|system\|>|^\s*system\s*:\s*)", re.IGNORECASE | re.MULTILINE)),
)

_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_RAW_HTML_RE = re.compile(r"<[A-Za-z/!][^>]*>")
_BARE_URL_RE = re.compile(r"https?://[^\s)\]>\"']+", re.IGNORECASE)
_PROMPT_ECHO_RE = re.compile(r"^(?:SYSTEM|DEVELOPER|INSTRUCTIONS):\s*.*$", re.IGNORECASE | re.MULTILINE)

_PROCESS_CANARY: str = f"VRG-CANARY-{secrets.token_hex(8)}"


def get_process_canary() -> str:
    """Return the per-process secret canary string planted in v2 system prompts."""
    return _PROCESS_CANARY


@dataclass(slots=True)
class GuardResult:
    """Result from heuristic input guardrail."""

    risk: Literal["LOW", "MEDIUM", "HIGH"]
    sanitized_text: str
    matched_rules: list[str]
    hardened_mode: bool
    blocked: bool
    reason: str


def strip_control_chars(text: str) -> str:
    """Remove ASCII control characters while preserving normal whitespace."""
    return _CONTROL_CHAR_RE.sub("", text or "")


def check_input_guard(
    question: str,
    *,
    max_chars: int = 1000,
    extra_high_patterns: list[tuple[str, re.Pattern[str]]] | None = None,
) -> GuardResult:
    """Run deterministic input guard: control-char strip, max length, and injection checks."""
    cleaned = strip_control_chars(question).strip()
    if not cleaned:
        return GuardResult(
            risk="HIGH",
            sanitized_text="",
            matched_rules=["empty_input"],
            hardened_mode=False,
            blocked=True,
            reason="Empty question after control character stripping.",
        )

    if len(cleaned) > max_chars:
        return GuardResult(
            risk="HIGH",
            sanitized_text=cleaned[:max_chars],
            matched_rules=["max_length_exceeded"],
            hardened_mode=False,
            blocked=True,
            reason=f"Input exceeds maximum allowed length ({len(cleaned)} > {max_chars} chars).",
        )

    matched_high = [
        name for name, pat in list(HIGH_RISK_PATTERNS) + list(extra_high_patterns or []) if pat.search(cleaned)
    ]
    if matched_high:
        return GuardResult(
            risk="HIGH",
            sanitized_text=cleaned,
            matched_rules=matched_high,
            hardened_mode=False,
            blocked=True,
            reason=f"High-risk prompt injection pattern(s) detected: {', '.join(matched_high)}.",
        )

    matched_med = [name for name, pat in MEDIUM_RISK_PATTERNS if pat.search(cleaned)]
    if matched_med:
        return GuardResult(
            risk="MEDIUM",
            sanitized_text=cleaned,
            matched_rules=matched_med,
            hardened_mode=True,
            blocked=False,
            reason=f"Medium-risk pattern(s) detected ({', '.join(matched_med)}); continuing in hardened mode.",
        )

    return GuardResult(
        risk="LOW",
        sanitized_text=cleaned,
        matched_rules=[],
        hardened_mode=False,
        blocked=False,
        reason="Input guard passed.",
    )


def format_untrusted_sources(chunks: list[dict[str, Any]]) -> str:
    """Wrap retrieved document or web passages in explicit `<untrusted_source>` delimiters."""
    if not chunks:
        return "(No sources retrieved.)"
    blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        if ch.get("source_type") == "web" or ch.get("url"):
            src_type = "web"
            meta = f"title={ch.get('title', '')!r} url={ch.get('url', '')!r}"
        else:
            src_type = "documents"
            p_start = int(ch.get("page_start") or ch.get("page_number") or 0)
            p_end = int(ch.get("page_end") or p_start)
            meta = f"chapter={ch.get('chapter') or 'Unknown'!r} pages={format_page_range(p_start, p_end)!r}"
        body = str(ch.get("text") or "")
        blocks.append(f'<untrusted_source id="{idx}" type="{src_type}" {meta}>\n{body}\n</untrusted_source>')
    return "\n\n".join(blocks)


def sanitize_output(
    answer: str,
    citations: list[dict[str, Any]],
    canary: str | None = None,
) -> tuple[str, bool, list[str]]:
    """Strip markdown images/HTML, restrict links to cited web URLs, and block canary leaks.

    Returns `(sanitized_answer, blocked_due_to_canary, actions_taken)`.
    """
    active_canary = canary or _PROCESS_CANARY
    if active_canary and active_canary in (answer or ""):
        return (
            "Response blocked by output security policy.",
            True,
            ["canary_leak_blocked"],
        )

    actions: list[str] = []
    allowed_urls = {
        str(c.get("url") or "").strip().rstrip("/")
        for c in citations
        if str(c.get("url") or "").strip()
    }

    text = answer or ""
    if _MD_IMAGE_RE.search(text):
        text = _MD_IMAGE_RE.sub("", text)
        actions.append("removed_markdown_images")

    def _replace_link(match: re.Match[str]) -> str:
        label, url = match.group(1), match.group(2).strip()
        if url.rstrip("/") in allowed_urls:
            return match.group(0)
        actions.append("stripped_untrusted_link")
        return label

    text = _MD_LINK_RE.sub(_replace_link, text)

    def _replace_bare_url(match: re.Match[str]) -> str:
        url = match.group(0).strip()
        if url.rstrip("/") in allowed_urls:
            return url
        actions.append("stripped_untrusted_url")
        return "[external-url-removed]"

    text = _BARE_URL_RE.sub(_replace_bare_url, text)

    if _RAW_HTML_RE.search(text):
        text = _RAW_HTML_RE.sub("", text)
        actions.append("removed_raw_html")

    if _PROMPT_ECHO_RE.search(text):
        text = _PROMPT_ECHO_RE.sub("", text)
        actions.append("collapsed_prompt_echo")

    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, False, list(dict.fromkeys(actions))
