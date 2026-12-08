#!/usr/bin/env python3
"""Add Exp5 airspace-opacity prompts to QaTa family CSVs (in-place safe copy)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def airspace_prompt(loc: str) -> str:
    loc = str(loc).rstrip(".")
    return f"Airspace opacity in {loc}."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="./data/qata_prompt_exp1_families")
    ap.add_argument("--dst", default="./data/qata_prompt_exp5")
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        df = pd.read_csv(src / f"{split}.csv")
        if "location_span" not in df.columns:
            raise KeyError("location_span required")
        df["prompt_airspace"] = [airspace_prompt(x) for x in df["location_span"]]
        # keep column order
        cols = [
            "Image",
            "Description",
            "prompt_location",
            "prompt_disease",
            "prompt_opacity",
            "prompt_airspace",
            "prompt_reason",
            "location_span",
        ]
        df = df[[c for c in cols if c in df.columns]]
        out = dst / f"{split}.csv"
        df.to_csv(out, index=False)
        print(f"wrote {out} n={len(df)} airspace_ex={df['prompt_airspace'].iloc[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
