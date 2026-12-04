#!/usr/bin/env python3
"""Generate mask-grounded prompts for QaTa train/test CSVs.

Writes CSV with columns:
  Image, Description (original),
  Description_mask_classic, Description_mask_rich, Description_mask_sized,
  Description_mask_bands, Description_mask_grid

``Description_mask_sized`` adds either a cm clause (compact lesion) or an
extent clause (``with focal|moderate|extensive involvement``) for diffuse /
irregular masks; only empty/missing GT falls back to classic.

``Description_mask_bands`` / ``_grid`` ablate location: 内中外带 only vs
上中下野×内中外带 (see ``agent_prompt/lung_zones.py``).

Usage::

  python scripts/generate_training_prompts.py --split test --limit 0
  python scripts/generate_training_prompts.py --split train
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="./config/training.yaml")
    ap.add_argument("--split", choices=["train", "test", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument(
        "--out-dir",
        default="./data/qata_prompt_enriched",
        help="directory for enriched CSVs",
    )
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    import sys
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import utils.config as config
    from agent_prompt.rich_prompts import prompts_from_mask

    cfg = config.load_cfg_from_cfg_file(args.config)

    jobs = []
    if args.split in ("train", "both"):
        jobs.append(("train", cfg.train_csv_path, cfg.train_root_path))
    if args.split in ("test", "both"):
        jobs.append(("test", cfg.test_csv_path, cfg.test_root_path))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split, csv_path, data_root in jobs:
        df = pd.read_csv(csv_path)
        n = len(df) if not args.limit else min(args.limit, len(df))
        print(f"[{split}] generating prompts for n={n}/{len(df)} from {csv_path}")

        classic_list, rich_list, sized_list = [], [], []
        bands_list, grid_list, meta = [], [], []
        n_sized_ok = 0
        for i in range(n):
            name = str(df.iloc[i]["Image"])
            gt_path = os.path.join(data_root, "GTs", name)
            if not os.path.isfile(gt_path):
                # keep original as fallback
                orig = str(df.iloc[i]["Description"])
                classic_list.append(orig)
                rich_list.append(orig)
                sized_list.append(orig)
                bands_list.append(orig)
                grid_list.append(orig)
                meta.append({"ok": False, "reason": "missing_gt"})
                continue
            mask = np.asarray(Image.open(gt_path).convert("L"))
            # masks are often stored transposed vs upright CXR in this repo's
            # MONAI pipeline; for zone geometry we use the file as-is (same as
            # clinical overlay when paired with PIL image). Zone grid is
            # relative, so keep file orientation.
            bundle = prompts_from_mask(mask)
            classic_list.append(bundle.classic)
            rich_list.append(bundle.rich)
            sized_list.append(bundle.sized)
            bands_list.append(bundle.bands)
            grid_list.append(bundle.grid)
            if bundle.size_ok:
                n_sized_ok += 1
            meta.append(
                {
                    "ok": True,
                    "extent": bundle.extent,
                    "laterality": bundle.laterality,
                    "n_areas": bundle.n_areas,
                    "zones": bundle.zones,
                    "band_zones": bundle.band_zones,
                    "grid_zones": bundle.grid_zones,
                    "area_ratio": round(bundle.area_ratio, 5),
                    "size_ok": bundle.size_ok,
                    "size_phrase": bundle.size_phrase,
                    "size_confidence": round(bundle.size_confidence, 3),
                    "size_reason": bundle.size_reason,
                }
            )
            if (i + 1) % 500 == 0 or i + 1 == n:
                print(f"  [{split}] {i+1}/{n} sized_ok={n_sized_ok}", flush=True)

        out = df.iloc[:n].copy()
        out["Description_mask_classic"] = classic_list
        out["Description_mask_rich"] = rich_list
        out["Description_mask_sized"] = sized_list
        out["Description_mask_bands"] = bands_list
        out["Description_mask_grid"] = grid_list
        # drop unnamed empty columns from source csv
        out = out.loc[:, [c for c in out.columns if not str(c).startswith("Unnamed")]]

        out_csv = out_dir / f"{split}.csv"
        out.to_csv(out_csv, index=False)

        # small side report
        import json

        report = {
            "split": split,
            "n": n,
            "sized_ok": n_sized_ok,
            "sized_rate": round(n_sized_ok / max(n, 1), 4),
            "out_csv": str(out_csv),
            "examples": [
                {
                    "image": str(out.iloc[j]["Image"]),
                    "original": str(out.iloc[j]["Description"]),
                    "mask_classic": classic_list[j],
                    "mask_rich": rich_list[j],
                    "mask_sized": sized_list[j],
                    "mask_bands": bands_list[j],
                    "mask_grid": grid_list[j],
                    **meta[j],
                }
                for j in range(min(8, n))
            ],
        }
        (out_dir / f"{split}_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[{split}] wrote {out_csv} sized_ok={n_sized_ok}/{n}")

    print(
        "Done. Use Description_mask_classic / rich / sized / bands / grid "
        "for training."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
