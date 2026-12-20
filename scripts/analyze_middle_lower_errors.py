#!/usr/bin/env python3
"""Test whether middle/lower overlap explains caption-mask zone disagreement."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from plot_centroid_stats import CSV_PATH, caption_to_bits, load_pair  # noqa: E402
from plot_error_vs_height import side_centroid  # noqa: E402
from plot_lung_relative_stats import CACHE_DIR, load_cache  # noqa: E402
from plot_zone_error_stats import (  # noqa: E402
    mask_to_bits_cxas,
    mask_to_bits_image,
    mask_to_bits_lung,
)

OUT = os.path.join(ROOT, "experiments/centroid_viz")
SIDES = ("left", "right")
ZONE_NAMES = ("upper", "middle", "lower")
# Lung-relative band covering the middle/lower centroid overlap.
OVERLAP_LO, OVERLAP_HI = 0.45, 0.70


def bit_acc(a, b):
    return float((a == b).mean())


def merge_mid_lower(bits):
    out = np.zeros((bits.shape[0], 4), dtype=np.float32)
    for si in range(2):
        out[:, si] = bits[:, si]
        out[:, 2 + si] = ((bits[:, 2 + si] > 0.5) | (bits[:, 4 + si] > 0.5)).astype(np.float32)
    return out


def zone_error_share(cap, pred):
    err = cap != pred
    total = int(err.sum())
    share = {}
    for zi, name in enumerate(ZONE_NAMES):
        n = int(err[:, zi * 2 : zi * 2 + 2].sum())
        share[name] = {"errors": n, "share": float(n / max(total, 1))}
    return {"total_bit_errors": total, "by_zone": share}


def lung_thirds(lung):
    ys = np.where(lung)[0]
    top, bot = int(ys.min()), int(ys.max())
    span = max(bot - top + 1, 1)
    bands = []
    for zi in range(3):
        y0 = top + zi * span // 3
        y1 = top + (zi + 1) * span // 3 if zi < 2 else bot + 1
        region = lung.copy()
        region[:y0] = False
        region[y1:] = False
        bands.append(region)
    return bands, float(top), float(bot)


def dice_pr(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = float((pred & gt).sum())
    ps, gs = float(pred.sum()), float(gt.sum())
    return {
        "dice": 0.0 if ps + gs == 0 else 2.0 * inter / (ps + gs),
        "precision": 0.0 if ps == 0 else inter / ps,
        "recall": 0.0 if gs == 0 else inter / gs,
        "area": float(pred.mean()),
    }


def soft_zone_weight(lung, top, bot, zone, fade=0.08):
    h = lung.shape[0]
    yy = np.arange(h)[:, None]
    rel = (yy - top) / max(bot - top, 1.0)
    edges = {"upper": (0.0, 1.0 / 3.0), "middle": (1.0 / 3.0, 2.0 / 3.0), "lower": (2.0 / 3.0, 1.0)}
    lo, hi = edges[zone]
    w = np.zeros((h, 1), dtype=np.float64)
    inside = (rel >= lo) & ((rel < hi) if zone != "lower" else (rel <= hi))
    w[inside] = 1.0
    if lo > 0:
        ramp = (rel >= lo - fade) & (rel < lo)
        w[ramp] = np.maximum(w[ramp], (rel[ramp] - (lo - fade)) / fade)
    if hi < 1:
        ramp = (rel > hi) & (rel <= hi + fade)
        w[ramp] = np.maximum(w[ramp], ((hi + fade) - rel[ramp]) / fade)
    return w * lung.astype(np.float64)


def collect():
    df = pd.read_csv(CSV_PATH)
    caps, img, lung_bits, cxas = [], [], [], []
    side_rows = []
    prior = {k: [] for k in ("hard", "soft", "bound")}
    for _, row in df.iterrows():
        _, gt = load_pair(row.Image)
        lungs = load_cache(CACHE_DIR, row.Image)
        cb = caption_to_bits(row.Description)
        caps.append(cb)
        img.append(mask_to_bits_image(gt))
        lung_bits.append(mask_to_bits_lung(gt, lungs))
        cxas.append(mask_to_bits_cxas(gt, lungs))

        hard = np.zeros_like(gt, dtype=bool)
        soft = np.zeros(gt.shape, dtype=np.float64)
        bound = np.zeros(gt.shape, dtype=np.float64)
        for si, side in enumerate(SIDES):
            lung = lungs[side]["lung"]
            if not lung.any():
                continue
            bands, top, bot = lung_thirds(lung)
            for zi, zone in enumerate(ZONE_NAMES):
                if cb[zi * 2 + si] > 0.5:
                    hard |= bands[zi]
                    soft = np.maximum(soft, soft_zone_weight(lung, top, bot, zone))
            got = side_centroid(gt, lung, side)
            if got is None:
                continue
            _, inf = got
            ys = np.where(inf)[0].astype(np.float64)
            if ys.size == 0 or bot <= top:
                continue
            cy = float((ys.mean() - top) / (bot - top))
            y0, y1 = float(ys.min()), float(ys.max())
            yy = np.arange(gt.shape[0])[:, None]
            fade = 0.05 * (bot - top)
            w = np.clip(1.0 - np.maximum(y0 - yy, 0) / max(fade, 1.0), 0, 1)
            w = np.minimum(w, np.clip(1.0 - np.maximum(yy - y1, 0) / max(fade, 1.0), 0, 1))
            bound = np.maximum(bound, w * lung.astype(np.float64))
            side_rows.append(
                {
                    "side": side,
                    "cy": cy,
                    "in_overlap": OVERLAP_LO <= cy <= OVERLAP_HI,
                    "cap_mid": bool(cb[2 + si] > 0.5),
                    "cap_low": bool(cb[4 + si] > 0.5),
                    "img_mid": bool(img[-1][2 + si] > 0.5),
                    "img_low": bool(img[-1][4 + si] > 0.5),
                    "lung_mid": bool(lung_bits[-1][2 + si] > 0.5),
                    "lung_low": bool(lung_bits[-1][4 + si] > 0.5),
                }
            )
        if gt.any():
            prior["hard"].append(dice_pr(hard, gt))
            prior["soft"].append(dice_pr(soft >= 0.5, gt))
            prior["bound"].append(dice_pr(bound >= 0.5, gt))
    return (
        np.stack(caps),
        {"img": np.stack(img), "lung": np.stack(lung_bits), "cxas": np.stack(cxas)},
        side_rows,
        prior,
    )


def stratify(side_rows, rule):
    mid_key = "img_mid" if rule == "img" else "lung_mid"
    low_key = "img_low" if rule == "img" else "lung_low"
    out = {}
    for band, flag in (("overlap", True), ("outside", False)):
        rows = [r for r in side_rows if r["in_overlap"] is flag]
        n = len(rows)
        mid_err = sum(r["cap_mid"] != r[mid_key] for r in rows)
        low_err = sum(r["cap_low"] != r[low_key] for r in rows)
        lower_as_mid = sum(r["cap_low"] and (not r["cap_mid"]) and r[mid_key] and (not r[low_key]) for r in rows)
        n_lower_only = sum(r["cap_low"] and (not r["cap_mid"]) for r in rows)
        out[band] = {
            "n_sides": n,
            "middle_bit_err": float(mid_err / max(n, 1)),
            "lower_bit_err": float(low_err / max(n, 1)),
            "lower_only_as_middle": int(lower_as_mid),
            "n_lower_only": int(n_lower_only),
            "lower_only_as_middle_rate": float(lower_as_mid / max(n_lower_only, 1)),
        }
    return out


def mean_prior(rows):
    keys = ("dice", "precision", "recall", "area")
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def main():
    os.makedirs(OUT, exist_ok=True)
    cap, preds, side_rows, prior = collect()
    methods = {}
    for name, pred in preds.items():
        merged_cap = merge_mid_lower(cap)
        merged_pred = merge_mid_lower(pred)
        methods[name] = {
            "bit_acc": bit_acc(cap, pred),
            "exact": float((cap == pred).all(1).mean()),
            "merged_bit_acc": bit_acc(merged_cap, merged_pred),
            "error_share": zone_error_share(cap, pred),
        }
        if name in ("img", "lung"):
            methods[name]["strata"] = stratify(side_rows, name)
    stats = {
        "n": int(cap.shape[0]),
        "overlap_band": [OVERLAP_LO, OVERLAP_HI],
        "methods": methods,
        "priors": {k: mean_prior(v) for k, v in prior.items()},
        "n_sides": len(side_rows),
        "n_sides_overlap": int(sum(r["in_overlap"] for r in side_rows)),
    }
    path = os.path.join(OUT, "middle_lower_error_analysis.json")
    with open(path, "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
