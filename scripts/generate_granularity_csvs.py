#!/usr/bin/env python3
"""Build paper Table-3 text-granularity CSVs (train/test).

Variants (QaTa three-slot Description → truncated prompts):
  no_text          — empty string (w/o text)
  nature           — stage1 only
  quantity         — stage2 only
  nature_quantity  — stage1 + stage2
  location         — stage3 only
  nature_location  — stage1 + stage3
  quantity_location— stage2 + stage3
  full             — stage1 + stage2 + stage3 (original)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _split(text: str):
    t = str(text).strip()
    if t.endswith("."):
        t = t[:-1]
    parts = [p.strip() for p in t.split(",")]
    if len(parts) >= 3:
        return parts[0], parts[1], ", ".join(parts[2:])
    if len(parts) == 2:
        return parts[0], parts[1], "unspecified lung"
    return "Unilateral pulmonary infection", "one infected area", t or "unspecified lung"


def rewrite(text: str, variant: str) -> str:
    if variant == "no_text":
        return ""
    if variant == "full":
        s = str(text).strip()
        return s if s.endswith(".") else f"{s}."
    nature, quantity, location = _split(text)
    loc = location.rstrip(".")
    if variant == "nature_quantity":
        return f"{nature}, {quantity}."
    if variant == "location":
        return f"{loc}."
    if variant == "nature":
        return f"{nature}."
    if variant == "quantity":
        return f"{quantity}."
    if variant == "nature_location":
        return f"{nature}, {loc}."
    if variant == "quantity_location":
        return f"{quantity}, {loc}."
    raise ValueError(variant)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src-dir",
        default="../autodl-tmp/data/QaTa-COV19-v2/prompt",
    )
    ap.add_argument(
        "--out-dir",
        default="./data/qata_prompt_granularity",
    )
    ap.add_argument(
        "--variants",
        default="no_text,nature,quantity,nature_quantity,location,nature_location,quantity_location,full",
    )
    args = ap.parse_args()

    src = Path(args.src_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    for split in ("train", "test"):
        df = pd.read_csv(src / f"{split}.csv")
        # keep only Image + Description (+ drop Unnamed)
        cols = [c for c in df.columns if not str(c).startswith("Unnamed")]
        df = df[cols]
        assert "Image" in df.columns and "Description" in df.columns
        for v in variants:
            out_df = df[["Image"]].copy()
            out_df["Description"] = [rewrite(t, v) for t in df["Description"]]
            path = out / f"{split}_{v}.csv"
            # keep empty no_text captions as "" (not NaN) on round-trip
            out_df.to_csv(path, index=False, na_rep="")
            # quick token-ish length peek
            lens = out_df["Description"].astype(str).str.len()
            print(
                f"Wrote {path} n={len(out_df)} "
                f"desc_len mean={lens.mean():.1f} empty={(out_df['Description']=='').sum()}",
                flush=True,
            )
            print("  e.g.", repr(out_df["Description"].iloc[0])[:120], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
