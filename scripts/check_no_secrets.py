"""Scan all git-tracked files for leaked API key patterns or unignored secret files."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("groq_key", re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b")),
    ("pinecone_key", re.compile(r"\bpcsk_[A-Za-z0-9_-]{20,}\b")),
    ("google_gemini_key", re.compile(r"\bAIza[0-9A-Za-z_-]{25,}\b")),
    ("tavily_key", re.compile(r"\btvly-(?:dev-|prod-)?[A-Za-z0-9]{20,}\b")),
    ("langfuse_secret", re.compile(r"\bsk-lf-[0-9a-f-]{16,}\b", re.IGNORECASE)),
    ("openai_or_bearer", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9]{24,}\b")),
)

ENV_VALUE_RE = re.compile(
    r"^(?:GROQ_API_KEY|GEMINI_API_KEY|PINECONE_API_KEY|TAVILY_API_KEY|COHERE_API_KEY|LANGFUSE_SECRET_KEY)\s*=\s*(\S+)",
    re.MULTILINE,
)


def scan_paths(paths: list[Path], *, root: Path = ROOT_DIR) -> list[dict[str, str]]:
    """Return list of secret findings across `paths`."""
    findings: list[dict[str, str]] = []
    for path in paths:
        rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        if rel.replace("\\", "/").endswith(".env") or "/.env." in rel.replace("\\", "/"):
            if not rel.endswith(".env.example"):
                findings.append({"file": rel, "rule": "tracked_env_file"})
                continue
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        for name, pat in SECRET_PATTERNS:
            if pat.search(text):
                findings.append({"file": rel, "rule": name})

        if not rel.endswith(".env.example"):
            for m in ENV_VALUE_RE.finditer(text):
                val = m.group(1).strip().strip("\"'")
                if val and not val.startswith(("${", "stub", "dummy", "fake", "your_", "<")):
                    findings.append({"file": rel, "rule": "populated_env_var"})
    return findings


def get_tracked_files(root: Path = ROOT_DIR) -> list[Path]:
    """Return all tracked files from `git ls-files`."""
    out = subprocess.check_output(["git", "ls-files"], cwd=root, text=True)
    return [root / line.strip() for line in out.splitlines() if line.strip()]


def main() -> int:
    """Exit 0 if zero tracked secrets found, 1 otherwise."""
    tracked = get_tracked_files(ROOT_DIR)
    findings = scan_paths(tracked, root=ROOT_DIR)
    if findings:
        print("SECRET CHECK FAILED:")
        for item in findings:
            print(f"  - {item['file']}: {item['rule']}")
        return 1
    print(f"PASS: scanned {len(tracked)} git-tracked files, 0 secret patterns found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
