"""Distilled local binary/cross-encoder relevance grader backend (Phase G1)."""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from backend.app.config import Settings, get_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _load_hf_classifier(model_dir: str) -> tuple[Any, Any]:
    """Lazily load saved HuggingFace tokenizer + sequence classification model."""
    path = Path(model_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Distilled grader artifacts not found at {path}. "
            "Train via training/train_grader.py (see training/COLAB_INSTRUCTIONS.md) first."
        )
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required when GRADER_BACKEND=distilled. "
            "Install transformers + torch or switch GRADER_BACKEND=llm."
        ) from exc

    tok = AutoTokenizer.from_pretrained(str(path))
    model = AutoModelForSequenceClassification.from_pretrained(str(path))
    model.eval()
    return tok, model


def _hf_score_pairs(question: str, texts: list[str], model_dir: Path) -> list[float]:
    """Compute relevance probabilities in `[0, 1]` for `(question, text)` pairs."""
    import torch

    tok, model = _load_hf_classifier(str(model_dir))
    encoded = tok(
        [question] * len(texts),
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**encoded).logits
        if logits.shape[-1] == 1:
            probs = torch.sigmoid(logits.squeeze(-1)).tolist()
        else:
            probs = torch.softmax(logits, dim=-1)[:, 1].tolist()
    return [max(0.0, min(1.0, float(p))) for p in probs]


def score_passages_distilled(
    question: str,
    chunks: list[dict[str, Any]],
    *,
    threshold: float | None = None,
    model_path: Path | None = None,
    settings: Settings | None = None,
    scorer_fn: Callable[[str, list[str]], list[float]] | None = None,
) -> dict[str, Any]:
    """Score retrieved chunks with the distilled grader (0 LLM calls).

    Returns `{sufficient, useful_chunks, max_prob, probs, reason, kept_chunks}`.
    """
    cfg = settings or get_settings()
    thresh = cfg.DISTILLED_GRADER_THRESHOLD if threshold is None else float(threshold)
    m_path = model_path or cfg.DISTILLED_GRADER_MODEL_PATH

    if not chunks:
        return {
            "sufficient": False,
            "useful_chunks": [],
            "max_prob": 0.0,
            "probs": [],
            "reason": "Distilled grader: no passages provided.",
            "kept_chunks": [],
        }

    texts = [str(c.get("text") or "") for c in chunks]
    raw_probs = scorer_fn(question, texts) if scorer_fn is not None else _hf_score_pairs(question, texts, m_path)
    probs = [0.0 if math.isnan(float(p)) else round(float(p), 4) for p in raw_probs]

    useful_indices = [idx for idx, p in enumerate(probs, start=1) if p >= thresh]
    max_prob = max(probs) if probs else 0.0
    sufficient = len(useful_indices) > 0
    kept_chunks = [chunks[i - 1] for i in useful_indices] if useful_indices else list(chunks)

    if sufficient:
        reason = (
            f"Distilled grader accepted passage(s) {useful_indices} "
            f"(max_p={max_prob:.3f} >= {thresh:.2f})."
        )
    else:
        reason = (
            f"Distilled grader flagged evidence insufficient (max_p={max_prob:.3f} < {thresh:.2f}); "
            "rewrite query using specific technical terminology from the domain."
        )

    return {
        "sufficient": sufficient,
        "useful_chunks": useful_indices,
        "max_prob": max_prob,
        "probs": probs,
        "reason": reason,
        "kept_chunks": kept_chunks,
    }
