#!/usr/bin/env python3
"""Zero-training probe: K=2 bands and caption/pred bounds as spatial gates."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

from plot_centroid_stats import caption_to_bits, named_zones
from plot_lung_relative_stats import CACHE_DIR, load_cache
from probe_spatial_guide import (
    FLOOR,
    SIDES,
    dice_iou,
    gate,
    infer,
    load_gt,
    summarize,
)

OUT = os.path.join(ROOT, "experiments/spatial_k2_bounds_probe.json")
CUT = 0.50


def lung_rel_band(lung, y0_rel, y1_rel):
    ys = np.where(lung)[0]
    out = np.zeros_like(lung, dtype=bool)
    if ys.size == 0:
        return out
    top, bot = int(ys.min()), int(ys.max())
    span = max(bot - top, 1)
    y0 = int(round(top + y0_rel * span))
    y1 = int(round(top + y1_rel * span))
    y0 = max(top, min(bot, y0))
    y1 = max(y0 + 1, min(bot + 1, y1))
    out[y0:y1] = lung[y0:y1]
    return out


def soften(hard, lung_union):
    hard = hard.astype(np.float32)
    if hard.max() == 0:
        return hard
    soft = gaussian_filter(hard, sigma=(6.0, 2.0))
    mx = float(soft.max())
    if mx > 0:
        soft = soft / mx
    return (np.clip(soft, 0.0, 1.0) * lung_union.astype(np.float32)).astype(np.float32)


def k2_maps(bits, lungs):
    hard = np.zeros((224, 224), dtype=np.float32)
    lung_union = np.zeros((224, 224), dtype=bool)
    for side in SIDES:
        lung = lungs[side]["lung"]
        lung_union |= lung
        named = named_zones(bits, side)
        if not named:
            continue
        has_up = 0 in named
        has_low = (1 in named) or (2 in named)
        if has_up and has_low:
            hard[lung] = 1.0
        elif has_up:
            hard[lung_rel_band(lung, 0.0, CUT)] = 1.0
        else:
            hard[lung_rel_band(lung, CUT, 1.0)] = 1.0
    return hard, soften(hard, lung_union)


def caption_bound_maps(bits, lungs):
    hard = np.zeros((224, 224), dtype=np.float32)
    lung_union = np.zeros((224, 224), dtype=bool)
    ranges = {0: (0.00, 0.42), 1: (0.40, 0.62), 2: (0.46, 1.00)}
    for side in SIDES:
        lung = lungs[side]["lung"]
        lung_union |= lung
        named = named_zones(bits, side)
        if not named:
            continue
        if named == [0, 1, 2]:
            hard[lung] = 1.0
            continue
        y0 = min(ranges[z][0] for z in named)
        y1 = max(ranges[z][1] for z in named)
        hard[lung_rel_band(lung, y0, y1)] = 1.0
    return hard, soften(hard, lung_union)


def pred_bound_map(pred, lungs):
    hard = np.zeros((224, 224), dtype=np.float32)
    lung_union = np.zeros((224, 224), dtype=bool)
    for side in SIDES:
        lung = lungs[side]["lung"]
        lung_union |= lung
        inf = pred & lung
        if not inf.any():
            continue
        ys = np.where(inf)[0]
        y0, y1 = int(ys.min()), int(ys.max())
        band = lung.copy()
        band[:y0] = False
        band[y1 + 1 :] = False
        hard[band] = 1.0
    if hard.max() == 0:
        hard[lung_union] = 1.0
    return hard


def gt_bound_map(gt, lungs):
    return pred_bound_map(gt, lungs)


def coverage(names, priors):
    dices, recalls = [], []
    for name, prior in zip(names, priors):
        gt = load_gt(name)
        d, _, _, _, _ = dice_iou(prior > 0.5, gt)
        rec = 0.0 if gt.sum() == 0 else float(((prior > 0.5) & gt).sum()) / float(gt.sum())
        dices.append(d)
        recalls.append(rec)
    return {"mean_dice": float(np.mean(dices)), "mean_recall": float(np.mean(recalls))}


def eval_gate(names, probs, priors, floor):
    rows = [
        dice_iou(gate(prob, prior, floor) > 0.5, load_gt(name))
        for name, prob, prior in zip(names, probs, priors)
    ]
    return summarize(rows)


def main():
    os.chdir(ROOT)
    loc_df = pd.read_csv("./data/prompt_gran/test_location.csv")
    names = list(loc_df.Image)
    lungs_all = [load_cache(CACHE_DIR, n) for n in names]
    gts = [load_gt(n) for n in names]

    print("infer official_notext", flush=True)
    got, notext_probs = infer(
        "./save_model/official_notext.ckpt",
        "./data/prompt_gran/test_no_text.csv",
        empty_text=True,
    )
    assert got == names
    print("infer official_loc", flush=True)
    got, loc_probs = infer(
        "./save_model/official_loc.ckpt",
        "./data/prompt_gran/test_location.csv",
        empty_text=False,
    )
    assert got == names

    priors = {
        "k2_hard": [],
        "k2_soft": [],
        "cap_bound_hard": [],
        "cap_bound_soft": [],
        "notext_bound": [],
        "loc_bound": [],
        "gt_bound": [],
    }
    for i, name in enumerate(names):
        bits = caption_to_bits(loc_df.Description.iloc[i])
        lungs = lungs_all[i]
        k2_h, k2_s = k2_maps(bits, lungs)
        cb_h, cb_s = caption_bound_maps(bits, lungs)
        priors["k2_hard"].append(k2_h)
        priors["k2_soft"].append(k2_s)
        priors["cap_bound_hard"].append(cb_h)
        priors["cap_bound_soft"].append(cb_s)
        priors["notext_bound"].append(pred_bound_map(notext_probs[i] > 0.5, lungs))
        priors["loc_bound"].append(pred_bound_map(loc_probs[i] > 0.5, lungs))
        priors["gt_bound"].append(gt_bound_map(gts[i], lungs))

    results = {"n": len(names), "cut": CUT, "floor": FLOOR, "prior_coverage": {}, "runs": {}}
    for key, arr in priors.items():
        results["prior_coverage"][key] = coverage(names, arr)
        print("coverage", key, results["prior_coverage"][key], flush=True)

    jobs = [
        ("official_notext", notext_probs, ["k2_soft", "cap_bound_soft", "notext_bound", "gt_bound"]),
        ("official_loc", loc_probs, ["k2_soft", "cap_bound_soft", "loc_bound", "gt_bound"]),
    ]
    for tag, probs, keys in jobs:
        base = summarize([dice_iou(p > 0.5, gt) for p, gt in zip(probs, gts)])
        run = {"base": base, "gated": {}}
        print(tag, "base", base, flush=True)
        for key in keys:
            for floor, fname in ((0.0, "hard"), (FLOOR, "soft")):
                scored = eval_gate(names, probs, priors[key], floor)
                run["gated"]["%s_%s" % (key, fname)] = scored
                print(tag, key, fname, scored, flush=True)
        results["runs"][tag] = run

    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
