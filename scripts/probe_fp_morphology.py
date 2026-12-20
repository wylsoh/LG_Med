#!/usr/bin/env python3
"""Zero-training diagnosis of official_notext false positives on QaTa test (PIL space).

FP pixels split into: isolated components (no GT overlap), extension of a true component
outside the GT vertical extent of that side, fringe inside the extent. Reports micro Dice
ceilings when each class is removed, and plain CXAS lung-mask gating.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.ndimage import binary_dilation, label

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

from plot_lung_relative_stats import CACHE_DIR, load_cache
from probe_spatial_guide import load_gt

PRED_NPZ = "/tmp/notext_preds_test.npz"
OUT = os.path.join(ROOT, "experiments/fp_morphology_probe.json")
EIGHT = np.ones((3, 3), dtype=bool)


def micro(tp, fp, fn):
    return {"dice": round(2 * tp / (2 * tp + fp + fn), 4), "iou": round(tp / (tp + fp + fn), 4)}


def main():
    z = np.load(PRED_NPZ, allow_pickle=True)
    names, preds = list(z["names"]), np.unpackbits(z["bits"], axis=-1)[..., :224].astype(bool)
    S = {k: 0 for k in ("tp", "fp", "fn", "iso", "ext", "fringe", "fp_out_lung", "fp_out_lung_d5",
                        "tp_out_lung", "tp_out_lung_d5", "iso_no_gt_side")}
    iso_areas, true_areas, iso_out_lung, n_img_iso = [], [], [], 0
    for name, pred in zip(names, preds):
        gt = load_gt(name)
        lungs = load_cache(CACHE_DIR, name)
        L = lungs["left"]["lung"] | lungs["right"]["lung"]
        Ld = binary_dilation(L, iterations=5)
        fp = pred & ~gt
        S["tp"] += int((pred & gt).sum())
        S["fp"] += int(fp.sum())
        S["fn"] += int((~pred & gt).sum())
        S["fp_out_lung"] += int((fp & ~L).sum())
        S["fp_out_lung_d5"] += int((fp & ~Ld).sum())
        S["tp_out_lung"] += int((pred & gt & ~L).sum())
        S["tp_out_lung_d5"] += int((pred & gt & ~Ld).sum())

        lab, n = label(pred, structure=EIGHT)
        iso = np.zeros_like(pred)
        for c in range(1, n + 1):
            comp = lab == c
            if (comp & gt).any():
                true_areas.append(int(comp.sum()))
            else:
                iso |= comp
                iso_areas.append(int(comp.sum()))
                iso_out_lung.append(float((comp & ~L).sum()) / comp.sum())
        n_img_iso += int(iso.any())
        S["iso"] += int(iso.sum())

        band = np.zeros_like(pred)
        for cols in (slice(0, 112), slice(112, 224)):
            rows = np.where(gt[:, cols].any(1))[0]
            if rows.size:
                band[rows.min(): rows.max() + 1, cols] = True
            else:
                S["iso_no_gt_side"] += int(iso[:, cols].sum())
        att = fp & ~iso
        S["ext"] += int((att & ~band).sum())
        S["fringe"] += int((att & band).sum())

    tp, fp, fn = S["tp"], S["fp"], S["fn"]
    res = {
        "pixels": S,
        "fp_share": {k: round(S[k] / fp, 3) for k in ("iso", "ext", "fringe", "fp_out_lung", "fp_out_lung_d5")},
        "base": micro(tp, fp, fn),
        "ceiling_remove_iso": micro(tp, fp - S["iso"], fn),
        "ceiling_remove_ext": micro(tp, fp - S["ext"], fn),
        "ceiling_remove_iso_ext": micro(tp, fp - S["iso"] - S["ext"], fn),
        "ceiling_remove_all_fp": micro(tp, 0, fn),
        "ceiling_remove_all_fn": micro(tp + fn, fp, 0),
        "lung_gate": micro(tp - S["tp_out_lung"], fp - S["fp_out_lung"], fn + S["tp_out_lung"]),
        "lung_gate_dil5": micro(tp - S["tp_out_lung_d5"], fp - S["fp_out_lung_d5"], fn + S["tp_out_lung_d5"]),
        "iso_components": {
            "n": len(iso_areas), "images": n_img_iso,
            "area_median": float(np.median(iso_areas)) if iso_areas else 0,
            "area_p90": float(np.percentile(iso_areas, 90)) if iso_areas else 0,
            "frac_mostly_out_lung": round(float(np.mean(np.array(iso_out_lung) > 0.5)), 3) if iso_out_lung else 0,
        },
        "true_components": {"n": len(true_areas), "area_median": float(np.median(true_areas))},
    }
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
