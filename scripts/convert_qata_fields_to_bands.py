#!/usr/bin/env python3
"""Convert original QaTa upper/middle/lower locations → inner/central/outer.

Keeps nature + quantity from the GT caption; rewrites only the location slot
using mask mass inside the *original* field support (SGSeg Fig.4 correspondence).

Writes:
  data/qata_prompt_enriched/{train,test}_from_fields_bands.csv  (Description=bands)
  data/qata_prompt_enriched/{split}_fields_to_bands_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--config", default="./config/training.yaml")
    ap.add_argument("--out-dir", default="./data/qata_prompt_enriched")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import utils.config as config
    from agent_prompt.lung_zones import convert_fields_prompt_to_bands

    cfg = config.load_cfg_from_cfg_file(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    if args.split in ("train", "both"):
        jobs.append(("train", cfg.train_csv_path, cfg.train_root_path))
    if args.split in ("test", "both"):
        jobs.append(("test", cfg.test_csv_path, cfg.test_root_path))

    for split, csv_path, data_root in jobs:
        df = pd.read_csv(csv_path)
        n = len(df) if not args.limit else min(args.limit, len(df))
        print(f"[{split}] convert fields→bands n={n}/{len(df)}")

        bands_list, meta = [], []
        n_changed = 0
        for i in range(n):
            name = str(df.iloc[i]["Image"])
            orig = str(df.iloc[i]["Description"])
            gt_path = os.path.join(data_root, "GTs", name)
            if not os.path.isfile(gt_path):
                bands_list.append(orig)
                meta.append({"ok": False, "reason": "missing_gt"})
                continue
            mask = np.asarray(Image.open(gt_path).convert("L"))
            img_name = name.replace("mask_", "", 1) if name.startswith("mask_") else name
            img_path = os.path.join(data_root, "Images", img_name)
            image = None
            if os.path.isfile(img_path):
                image = np.asarray(Image.open(img_path).convert("L"))
            info = convert_fields_prompt_to_bands(
                orig, mask, image=image, image_name=name, split=split
            )
            bands_list.append(info["prompt_bands"])
            if info["prompt_bands"] != info["prompt_fields"]:
                n_changed += 1
            meta.append(
                {
                    "ok": True,
                    "location_fields": info["location_fields"],
                    "location_bands": info["location_bands"],
                    "band_zones": info["band_zones"],
                    "changed": info["prompt_bands"] != info["prompt_fields"],
                }
            )
            if (i + 1) % 500 == 0 or i + 1 == n:
                print(f"  [{split}] {i+1}/{n} changed={n_changed}", flush=True)

        out = df.iloc[:n][["Image"]].copy()
        out["Description"] = bands_list
        out_csv = out_dir / f"{split}_from_fields_bands.csv"
        out.to_csv(out_csv, index=False)

        # also keep a side-by-side enriched view
        side = df.iloc[:n][["Image", "Description"]].copy()
        side = side.rename(columns={"Description": "Description_fields"})
        side["Description_bands_from_fields"] = bands_list
        side_csv = out_dir / f"{split}_fields_bands_sidebyside.csv"
        side.to_csv(side_csv, index=False)

        report = {
            "split": split,
            "n": n,
            "changed": n_changed,
            "changed_rate": round(n_changed / max(n, 1), 4),
            "out_csv": str(out_csv),
            "examples": [
                {
                    "image": str(df.iloc[j]["Image"]),
                    "original": str(df.iloc[j]["Description"]),
                    "bands": bands_list[j],
                    **meta[j],
                }
                for j in range(min(12, n))
            ],
        }
        (out_dir / f"{split}_fields_to_bands_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[{split}] wrote {out_csv} changed={n_changed}/{n}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
