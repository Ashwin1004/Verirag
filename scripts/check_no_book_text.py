"""Verify no git-tracked file contains >=20 consecutive words copied from the copyrighted textbook."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CHUNKS = ROOT_DIR / "data" / "processed" / "chunks.jsonl"
WINDOW_WORDS = 20

_WORD_RE = re.compile(r"[a-z0-9]+")


def _normalize_words(text: str) -> list[str]:
    """Lowercase alphanumeric word sequence for resilient verbatim-overlap detection."""
    return _WORD_RE.findall((text or "").lower())


def build_textbook_ngram_set(chunks_path: Path, *, window: int = WINDOW_WORDS) -> set[tuple[str, ...]]:
    """Build all consecutive `window`-word n-grams from textbook `chunks.jsonl`."""
    ngrams: set[tuple[str, ...]] = set()
    for line in chunks_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        words = _normalize_words(str(rec.get("text") or ""))
        for i in range(0, max(0, len(words) - window + 1)):
            ngrams.add(tuple(words[i : i + window]))
    return ngrams


def scan_tracked_files_for_ngrams(
    paths: list[Path],
    ngrams: set[tuple[str, ...]],
    *,
    root: Path = ROOT_DIR,
    window: int = WINDOW_WORDS,
) -> list[dict[str, str]]:
    """Return matches where a file contains >=`window` consecutive words from `ngrams`."""
    findings: list[dict[str, str]] = []
    if not ngrams:
        return findings

    for path in paths:
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        words = _normalize_words(text)
        if len(words) < window:
            continue
        for i in range(0, len(words) - window + 1):
            if tuple(words[i : i + window]) in ngrams:
                rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
                findings.append({"file": rel, "sample": " ".join(words[i : i + window])[:120]})
                break
    return findings


def main() -> int:
    chunks_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CHUNKS
    out = subprocess.check_output(["git", "ls-files"], cwd=ROOT_DIR, text=True)
    tracked = [ROOT_DIR / line.strip() for line in out.splitlines() if line.strip()]

    if not chunks_path.exists():
        print(f"SKIP: textbook chunks file not present at {chunks_path}; scanned 0 chunks across {len(tracked)} files.")
        return 0

    ngrams = build_textbook_ngram_set(chunks_path, window=WINDOW_WORDS)
    findings = scan_tracked_files_for_ngrams(tracked, ngrams, root=ROOT_DIR, window=WINDOW_WORDS)
    if findings:
        print(f"FAIL: found >= {WINDOW_WORDS} consecutive textbook words in git-tracked files:")
        for hit in findings:
            print(f"  - {hit['file']}: {hit['sample']}...")
        return 1
    print(f"PASS: scanned {len(tracked)} git-tracked files against {len(ngrams)} textbook {WINDOW_WORDS}-grams; 0 leaks found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
