#!/usr/bin/env python3
"""Exp1: multi-family prompts for QaTa (location / disease / opacity / reason).

Writes ``data/qata_prompt_exp1_families/{train,test}.csv`` with columns:

  Image
  Description          — original Stage1+2+3 location-style prompt (unchanged)
  prompt_location      — alias of Description (explicit family name)
  prompt_disease       — ``Segment pneumonia in {LOCATION}.``
  prompt_opacity       — ``Fluffy opacity in {LOCATION}.``
  prompt_reason        — ``Opacity in {LOCATION}; pneumonia?``
  location_span        — Stage3 location phrase only

LOCATION is parsed from the original Description (no extra labels).
All templates are kept ≤24 CXR-BERT tokens (GuideDecoder Conv1d is fixed at 24).

Negative prompts are **not** rows in this CSV; they are injected at train time
by ``QaTa(neg_sample_ratio=...)`` so the official test set stays clean.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def _split_slots(text: str) -> Tuple[str, str, str]:
    t = str(text).strip()
    if t.endswith("."):
        t = t[:-1]
    parts = [p.strip() for p in t.split(",")]
    if len(parts) >= 3:
        return parts[0], parts[1], ", ".join(parts[2:])
    if len(parts) == 2:
        return parts[0], parts[1], "unspecified lung"
    return "Unilateral pulmonary infection", "one infected area", t or "unspecified lung"


def _families(desc: str) -> Dict[str, str]:
    nature, quantity, location = _split_slots(desc)
    loc = location.rstrip(".")
    # Keep original Description intact as the location-family prompt
    original = str(desc).strip()
    if original and not original.endswith("."):
        original = original + "."
    return {
        "Description": original,
        "prompt_location": original,
        "prompt_disease": f"Segment pneumonia in {loc}.",
        "prompt_opacity": f"Fluffy opacity in {loc}.",
        "prompt_reason": f"Opacity in {loc}; pneumonia?",
        "location_span": loc,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-dir", default="../autodl-tmp/data/QaTa-COV19-v2/prompt")
    ap.add_argument("--out-dir", default="./data/qata_prompt_exp1_families")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        "./lib/BiomedVLP-CXR-BERT-specialized", trust_remote_code=True
    )

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = []

    for split in ("train", "test"):
        df = pd.read_csv(Path(args.src_dir) / f"{split}.csv")
        cols = [c for c in df.columns if not str(c).startswith("Unnamed")]
        df = df[cols]
        n = len(df) if not args.limit else min(args.limit, len(df))

        rows = []
        lens: Dict[str, List[int]] = {
            k: []
            for k in (
                "prompt_location",
                "prompt_disease",
                "prompt_opacity",
                "prompt_reason",
            )
        }
        for i in range(n):
            fam = _families(str(df.iloc[i]["Description"]))
            rows.append({"Image": df.iloc[i]["Image"], **fam})
            for k in lens:
                lens[k].append(len(tok.encode(fam[k], add_special_tokens=True)))

        out_df = pd.DataFrame(rows)
        path = out / f"{split}.csv"
        out_df.to_csv(path, index=False, na_rep="")
        stats = {
            k: {
                "mean": float(np.mean(v)),
                "max": int(np.max(v)),
                "over24": int(sum(1 for x in v if x > 24)),
            }
            for k, v in lens.items()
        }
        print(f"Wrote {path} n={n}", flush=True)
        for k, st in stats.items():
            print(
                f"  {k}: token mean={st['mean']:.1f} max={st['max']} >24={st['over24']}",
                flush=True,
            )
            print(f"    e.g. {rows[0][k]!r}"[:140], flush=True)
        report.append({"split": split, "n": n, "token_stats": stats})

    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"Wrote {out / 'report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
