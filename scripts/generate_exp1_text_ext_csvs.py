#!/usr/bin/env python3
"""Exp1: extend QaTa text with location + opacity/disease morphology.

Writes Image/Description CSVs under ``data/qata_prompt_exp1/``.

Rules
-----
* Official split only (same Image IDs as ``prompt/{train,test}.csv``).
* Opacity class is derived from **GT geometry** (area ratio + compactness),
  not from external disease labels → no extra annotation leakage.
* Negative prompts are **not** mixed into these CSVs; train-time negatives
  are handled by ``QaTa(neg_sample_ratio=...)`` so the official test CSV
  stays positive-only.

Prompt shape (CXR-BERT ``max_length=24``)::

  "{Opacity phrase}, {N foci}, {location}."
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image


def _opacity_and_quantity(bin_m: np.ndarray, n_comp: int) -> Tuple[str, str]:
    area_ratio = float(bin_m.mean())
    ys, xs = np.where(bin_m > 0.5)
    if len(ys) == 0:
        return "No pulmonary infection", "zero foci"
    h = float(ys.max() - ys.min() + 1)
    w = float(xs.max() - xs.min() + 1)
    bbox = max(h * w, 1.0)
    compactness = float(len(ys)) / bbox  # 1 ≈ filled blob, low ≈ patchy

    # 棉絮 / GGO / consolidation — geometry heuristics only
    if area_ratio < 0.03 or compactness < 0.25:
        nature = "Focal cotton-wool opacities"
    elif area_ratio < 0.08:
        nature = "Patchy ground-glass opacities"
    else:
        nature = "Consolidation-type opacities"

    n = int(max(1, min(6, n_comp if n_comp > 0 else (1 if area_ratio < 0.05 else 2))))
    words = {
        1: "one",
        2: "two",
        3: "three",
        4: "four",
        5: "five",
        6: "six",
    }
    qty = f"{words[n]} focus" if n == 1 else f"{words[n]} foci"
    return nature, qty


def _build_prompt(mask: np.ndarray, location_fn, n_comp_fn) -> str:
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 3:
        m = m.squeeze()
    if m.max() > 1.5:
        m = (m > 127).astype(np.float32)
    else:
        m = (m > 0.5).astype(np.float32)

    _zones, n_comp, _lat = n_comp_fn(m)
    nature, qty = _opacity_and_quantity(m, int(n_comp))
    if nature.startswith("No pulmonary"):
        return "No pulmonary infection."

    loc = location_fn(m)
    prompt = f"{nature}, {qty}, {loc}."
    if len(prompt) > 120:
        prompt = f"{nature}, {qty}, {loc.split(' and ')[0]}."
    return prompt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src-dir",
        default="../autodl-tmp/data/QaTa-COV19-v2/prompt",
    )
    ap.add_argument(
        "--data-root",
        default="../autodl-tmp/data/QaTa-COV19-v2",
    )
    ap.add_argument(
        "--out-dir",
        default="./data/qata_prompt_exp1",
    )
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from agent_prompt.features import mask_zone_occupation
    from agent_prompt.lung_zones import field_zones_from_mask, format_location_fields
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        "./lib/BiomedVLP-CXR-BERT-specialized", trust_remote_code=True
    )

    def location_fn(bin_m: np.ndarray) -> str:
        zones = field_zones_from_mask(bin_m) or ["unspecified lung"]
        return format_location_fields(zones)

    def n_comp_fn(bin_m: np.ndarray):
        return mask_zone_occupation(bin_m, thresh=0.5)

    src = Path(args.src_dir)
    data_root = Path(args.data_root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    report = []
    for split, sub in (("train", "Train"), ("test", "Test")):
        df = pd.read_csv(src / f"{split}.csv")
        cols = [c for c in df.columns if not str(c).startswith("Unnamed")]
        df = df[cols]
        n = len(df) if not args.limit else min(args.limit, len(df))
        descs = []
        token_lens = []
        opacity_hist: Dict[str, int] = {}
        for i in range(n):
            name = str(df.iloc[i]["Image"])
            gt = np.array(Image.open(data_root / sub / "GTs" / name))
            prompt = _build_prompt(gt, location_fn, n_comp_fn)
            descs.append(prompt)
            head = prompt.split(",")[0]
            opacity_hist[head] = opacity_hist.get(head, 0) + 1
            ids = tok.encode(prompt, add_special_tokens=True)
            token_lens.append(len(ids))
            if (i + 1) % 1000 == 0:
                print(f"[{split}] {i+1}/{n}", flush=True)

        out_df = pd.DataFrame({"Image": df["Image"].iloc[:n].tolist(), "Description": descs})
        path = out / f"{split}.csv"
        out_df.to_csv(path, index=False, na_rep="")
        tl = np.array(token_lens)
        print(
            f"Wrote {path} n={n} token_len mean={tl.mean():.1f} "
            f"p95={np.percentile(tl,95):.0f} max={tl.max()} "
            f">24={(tl>24).sum()}",
            flush=True,
        )
        print("  opacity hist:", opacity_hist, flush=True)
        print("  e.g.", repr(descs[0])[:140], flush=True)
        report.append(
            {
                "split": split,
                "n": n,
                "token_mean": float(tl.mean()),
                "token_p95": float(np.percentile(tl, 95)),
                "token_max": int(tl.max()),
                "over24": int((tl > 24).sum()),
                "opacity_hist": opacity_hist,
                "example": descs[0],
            }
        )

    import json

    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"Wrote {out/'report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
