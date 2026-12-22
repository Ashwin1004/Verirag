"""Fine-tune a compact binary relevance classifier as VeriRAG's distilled grader (Phase G1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DEFAULT_DATA_JSONL = ROOT_DIR / "training" / "data" / "grader_pairs.jsonl"
DEFAULT_OUT_DIR = ROOT_DIR / "training" / "artifacts" / "distilled_grader"


def load_pairs(path: Path) -> list[dict[str, Any]]:
    """Load training pairs from JSONL."""
    if not path.exists():
        raise FileNotFoundError(f"Training data not found: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def train_classifier(
    *,
    data_path: Path = DEFAULT_DATA_JSONL,
    output_dir: Path = DEFAULT_OUT_DIR,
    base_model: str = "distilbert-base-uncased",
    epochs: int = 4,
    batch_size: int = 16,
    lr: float = 2e-5,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Train sequence classifier with class weighting, F1 early stopping, and threshold sweep."""
    pairs = load_pairs(data_path)
    pos = sum(1 for p in pairs if int(p["label"]) == 1)
    neg = sum(1 for p in pairs if int(p["label"]) == 0)

    if dry_run:
        return {"dry_run": True, "total_pairs": len(pairs), "positives": pos, "negatives": neg}

    if len(pairs) < 10:
        raise RuntimeError(f"Too few training pairs ({len(pairs)}) to train distilled grader.")

    import numpy as np
    import torch
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    train_rows, val_rows = train_test_split(
        pairs,
        test_size=0.2,
        random_state=42,
        stratify=[int(p["label"]) for p in pairs],
    )
    tok = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    class _PairDS(Dataset):
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            r = self.rows[idx]
            return {"q": r["question"], "p": r["passage"], "y": int(r["label"])}

    def _collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        enc = tok(
            [b["q"] for b in batch],
            [b["p"] for b in batch],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([b["y"] for b in batch], dtype=torch.long)
        return enc

    train_loader = DataLoader(_PairDS(train_rows), batch_size=batch_size, shuffle=True, collate_fn=_collate)
    val_loader = DataLoader(_PairDS(val_rows), batch_size=batch_size, shuffle=False, collate_fn=_collate)

    n_pos_tr = max(1, sum(1 for r in train_rows if int(r["label"]) == 1))
    n_neg_tr = max(1, sum(1 for r in train_rows if int(r["label"]) == 0))
    weights = torch.tensor([1.0, n_neg_tr / n_pos_tr], dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    optim = torch.optim.AdamW(model.parameters(), lr=lr)

    best_f1 = -1.0
    best_thresh = 0.5
    output_dir.mkdir(parents=True, exist_ok=True)

    for _epoch in range(epochs):
        model.train()
        for batch in train_loader:
            optim.zero_grad()
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            logits = model(**inputs).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            optim.step()

        model.eval()
        val_probs: list[float] = []
        val_labels: list[int] = []
        with torch.no_grad():
            for batch in val_loader:
                labels = batch.pop("labels").tolist()
                inputs = {k: v.to(device) for k, v in batch.items()}
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
                val_probs.extend(probs)
                val_labels.extend(labels)

        for t in np.linspace(0.2, 0.8, 13):
            preds = [1 if p >= t else 0 for p in val_probs]
            tp = sum(1 for p, y in zip(preds, val_labels) if p == 1 and y == 1)
            fp = sum(1 for p, y in zip(preds, val_labels) if p == 1 and y == 0)
            fn = sum(1 for p, y in zip(preds, val_labels) if p == 0 and y == 1)
            f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
            if f1 > best_f1:
                best_f1 = float(f1)
                best_thresh = float(round(t, 3))
                model.save_pretrained(output_dir)
                tok.save_pretrained(output_dir)

    summary = {
        "base_model": base_model,
        "total_pairs": len(pairs),
        "val_best_f1": round(best_f1, 4),
        "calibrated_threshold": best_thresh,
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train distilled relevance grader")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_JSONL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--base-model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    res = train_classifier(
        data_path=args.data,
        output_dir=args.out_dir,
        base_model=args.base_model,
        epochs=args.epochs,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
