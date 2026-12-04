#!/usr/bin/env python3
"""Export a drop-in QaTa CSV whose Description column is a chosen variant.

Example::

  python scripts/export_prompt_csv_for_training.py \\
    --src data/qata_prompt_enriched/train.csv \\
    --column Description_mask_classic \\
    --out data/qata_prompt_enriched/train_classic.csv

Then point training.yaml DATA.train_csv_path to that file (keep image root).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument(
        "--column",
        default="Description_mask_classic",
        choices=[
            "Description",
            "Description_mask_classic",
            "Description_mask_rich",
            "Description_mask_sized",
            "Description_mask_bands",
            "Description_mask_grid",
        ],
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.src)
    if args.column not in df.columns:
        raise SystemExit(f"missing column {args.column}; have {list(df.columns)}")
    out = df[["Image"]].copy()
    out["Description"] = df[args.column].astype(str)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out} n={len(out)} using {args.column}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
