#!/usr/bin/env python3
"""Combo figure after rewriting exclusive zones by lung-relative thirds."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from plot_centroid_stats import (  # noqa: E402
    CSV_PATH,
    load_pair,
    named_zones,
    setup_font,
    zone_pattern,
)
from plot_error_vs_height import side_centroid  # noqa: E402
from plot_lung_relative_stats import CACHE_DIR, load_cache, lung_rel_y  # noqa: E402
from plot_zone_error_stats import mask_to_bits_lung  # noqa: E402
from plot_zone_problem_combo import H, SIDES, W, ZONES, plot_combo  # noqa: E402

OUT = os.path.join(ROOT, "experiments/paper_figures")


def collect():
    df = pd.read_csv(CSV_PATH)
    dens = {(s, z): np.zeros((H, W), dtype=np.float64) for s in SIDES for z in ZONES}
    n = {(s, z): 0 for s in SIDES for z in ZONES}
    lung_sum = {s: np.zeros((H, W), dtype=np.float64) for s in SIDES}
    lung_n = {s: 0 for s in SIDES}
    ys = {s: {z: [] for z in ZONES} for s in SIDES}
    for _, row in df.iterrows():
        _, gt = load_pair(row.Image)
        lungs = load_cache(CACHE_DIR, row.Image)
        bits = mask_to_bits_lung(gt, lungs)
        for side in SIDES:
            lung = lungs[side]["lung"]
            if lung.any():
                lung_sum[side] += lung.astype(np.float64)
                lung_n[side] += 1
            key = zone_pattern(named_zones(bits, side))
            if key not in ZONES:
                continue
            got = side_centroid(gt, lung, side)
            if got is None or not lung.any():
                continue
            _, inf = got
            dens[(side, key)] += inf.astype(np.float64)
            n[(side, key)] += 1
            rel = lung_rel_y(float(np.where(inf)[0].mean()), lung)
            if rel is not None:
                ys[side][key].append(float(rel))
    atlas = {}
    for k, s in dens.items():
        m = s / max(n[k], 1)
        atlas[k] = m / m.max() if m.max() > 0 else m
    lungs = {s: lung_sum[s] / max(lung_n[s], 1) for s in SIDES}
    return atlas, n, lungs, ys


def main():
    setup_font()
    os.makedirs(OUT, exist_ok=True)
    atlas, n, lungs, ys = collect()
    out = os.path.join(OUT, "fig23_lung_thirds_combo.png")
    plot_combo(atlas, n, lungs, ys, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
