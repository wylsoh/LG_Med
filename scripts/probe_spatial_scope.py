#!/usr/bin/env python3
"""Zero-training probe: gate existing preds with maps from lung3_scope captions."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

from plot_centroid_stats import caption_to_bits
from plot_lung_relative_stats import CACHE_DIR, load_cache
from probe_spatial_guide import FLOOR, dice_iou, gate, infer, load_gt, summarize, zone_maps

OUT = os.path.join(ROOT, "experiments/spatial_scope_probe.json")
SCOPE = "./data/prompt_gran/test_location_lung3_scope.csv"


def main():
    os.chdir(ROOT)
    scope = pd.read_csv(SCOPE)
    names = list(scope.Image)
    gts = [load_gt(n) for n in names]
    soft, lat = [], []
    for cap, name in zip(scope.Description, names):
        _, s, l = zone_maps(caption_to_bits(cap), load_cache(CACHE_DIR, name))
        soft.append(s)
        lat.append(l)
    rec = [
        0.0 if g.sum() == 0 else float(((p > 0.5) & g).sum()) / float(g.sum())
        for p, g in zip(soft, gts)
    ]
    res = {"n": len(names), "floor": FLOOR, "scope_soft_recall": float(np.mean(rec)), "runs": {}}
    print("scope_soft recall", res["scope_soft_recall"], flush=True)

    jobs = [
        ("official_notext", "./save_model/official_notext.ckpt", "./data/prompt_gran/test_no_text.csv", True),
        ("official_loc", "./save_model/official_loc.ckpt", "./data/prompt_gran/test_location.csv", False),
        (
            "loc_lung3",
            "./outputs/runs/1219_2333_loc_lung3_bs32/checkpoints/epoch23_dice0.8809.ckpt",
            "./data/prompt_gran/test_location_lung3.csv",
            False,
        ),
        (
            "loc_lung3_scopetext",
            "./outputs/runs/1219_2333_loc_lung3_bs32/checkpoints/epoch23_dice0.8809.ckpt",
            SCOPE,
            False,
        ),
    ]
    for tag, ckpt, csv_path, empty in jobs:
        got, probs = infer(ckpt, csv_path, empty_text=empty)
        assert got == names
        run = {"base": summarize([dice_iou(p > 0.5, g) for p, g in zip(probs, gts)]), "gated": {}}
        print(tag, "base", run["base"], flush=True)
        for key, pri in (("scope_soft", soft), ("scope_lat", lat)):
            for floor, fname in ((0.0, "hard"), (FLOOR, "soft")):
                rows = [dice_iou(gate(p, pr, floor) > 0.5, g) for p, pr, g in zip(probs, pri, gts)]
                run["gated"]["%s_%s" % (key, fname)] = summarize(rows)
                print(tag, key, fname, run["gated"]["%s_%s" % (key, fname)], flush=True)
        res["runs"][tag] = run
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
