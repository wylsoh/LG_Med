#!/usr/bin/env python3
"""Rebuild experiments/RESULTS_TABLE.json from RESULTS_TABLE.csv."""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "experiments" / "RESULTS_TABLE.csv"
JSON_PATH = ROOT / "experiments" / "RESULTS_TABLE.json"

PAPER = {
    "title": "Ariadne's Thread: Using Text Prompts to Improve Segmentation of Infected Areas from Chest X-ray Images",
    "venue": "MICCAI 2023",
    "arxiv": "2307.03942",
    "metrics": ["Acc", "Dice", "Jaccard"],
    "protocol": {
        "image_size": 224,
        "train_val_test": [5716, 1429, 2113],
        "loss": "DiceCE",
        "optimizer": "AdamW",
        "lr": "3e-4 cosine to 1e-6",
        "batch_size_paper": 32,
        "batch_size_repo_default": 16,
        "vision": "ConvNeXt-Tiny",
        "text": "CXR-BERT",
    },
    "table1_ours": {"acc": 0.9752, "dice": 0.8978, "jaccard": 0.8145},
}


def _coerce(key: str, value: str):
    if value is None or value == "":
        return None
    if key in {"acc", "dice", "jaccard", "lr"}:
        try:
            return float(value)
        except ValueError:
            return value
    if key in {"train_bs", "n_test"}:
        try:
            return int(float(value))
        except ValueError:
            return value
    if key in {"best_epoch", "stop_epoch"}:
        try:
            return int(float(value))
        except ValueError:
            return value
    return value


def main() -> None:
    rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
    for row in rows:
        for key in list(row):
            row[key] = _coerce(key, row[key])
    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "paper": PAPER,
        "rows": rows,
        "notes": [
            "Jaccard in evaluate.py is logged as MIoU (BinaryJaccardIndex).",
            "agent_langguide rows use per-image mean Dice/IoU; local_eval uses torchmetrics global aggregation.",
            "Paper batch=32; local/ablation typically batch=16.",
        ],
        "markdown": str(CSV_PATH.with_suffix(".md").relative_to(ROOT)),
    }
    JSON_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {JSON_PATH} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
