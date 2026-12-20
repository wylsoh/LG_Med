#!/usr/bin/env python3
"""Left/right lung vertical distributions for upper, middle, lower."""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from plot_centroid_stats import (  # noqa: E402
    CSV_PATH,
    NAVY,
    caption_to_bits,
    load_pair,
    named_zones,
    overlap_1d,
    setup_font,
    zone_pattern,
)
from plot_error_vs_height import side_centroid  # noqa: E402
from plot_lung_relative_stats import CACHE_DIR, load_cache, lung_rel_y  # noqa: E402

OUT = os.path.join(ROOT, "experiments/centroid_viz")
SIDES = ["left", "right"]
ZONES = ["upper", "middle", "lower"]
# Colorblind-friendly and well separated.
COLORS = {"upper": "#0072B2", "middle": "#009E73", "lower": "#D55E00"}
ZONE_CN = {"upper": "上", "middle": "中", "lower": "下"}
SIDE_CN = {"left": "左肺", "right": "右肺"}


def collect():
    df = pd.read_csv(CSV_PATH)
    data = {side: {z: [] for z in ZONES} for side in SIDES}
    for _, row in df.iterrows():
        _, gt = load_pair(row.Image)
        lungs = load_cache(CACHE_DIR, row.Image)
        bits = caption_to_bits(row.Description)
        for side in SIDES:
            key = zone_pattern(named_zones(bits, side))
            if key not in ZONES:
                continue
            lung = lungs[side]["lung"]
            got = side_centroid(gt, lung, side)
            if got is None or not lung.any():
                continue
            y_img, inf = got
            ys = np.where(inf)[0]
            rel = lung_rel_y(float(ys.mean()), lung)
            if rel is None:
                continue
            data[side][key].append(float(rel))
    return data


def _kde(vals, grid):
    vals = np.asarray(vals, dtype=np.float64)
    if vals.size < 5 or np.std(vals) < 1e-6:
        return None
    return gaussian_kde(vals)(grid)


def plot_side(vals_by_zone, zones, title, out_path):
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bins = np.linspace(0, 1, 26)
    grid = np.linspace(0, 1, 300)
    for zone in zones:
        ys = np.asarray(vals_by_zone[zone], dtype=np.float64)
        color = COLORS[zone]
        ax.hist(ys, bins=bins, density=True, histtype="stepfilled", alpha=0.28, color=color)
        dens = _kde(ys, grid)
        if dens is not None:
            ax.plot(grid, dens, color=color, lw=2.2,
                    label="%s  n=%d  中位 %.2f" % (ZONE_CN[zone], ys.size, np.median(ys)))
        ax.axvline(np.median(ys), color=color, ls="--", lw=1.1, alpha=0.9)
    ax.axvline(1 / 3, color="gray", ls=":", lw=1)
    ax.axvline(2 / 3, color="gray", ls=":", lw=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("肺内上下相对位置    0=肺尖    1=肺底")
    ax.set_ylabel("密度")
    ax.set_title(title, fontsize=13, color=NAVY)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def summarize(data):
    out = {}
    for side in SIDES:
        out[side] = {}
        for zone in ZONES:
            a = np.asarray(data[side][zone], dtype=np.float64)
            out[side][zone] = {
                "n": int(a.size),
                "mean": float(a.mean()) if a.size else None,
                "median": float(np.median(a)) if a.size else None,
                "q1": float(np.percentile(a, 25)) if a.size else None,
                "q3": float(np.percentile(a, 75)) if a.size else None,
            }
        if data[side]["middle"] and data[side]["lower"]:
            out[side]["overlap_middle_lower"] = overlap_1d(data[side]["middle"], data[side]["lower"])
        if data[side]["upper"] and data[side]["middle"]:
            out[side]["overlap_upper_middle"] = overlap_1d(data[side]["upper"], data[side]["middle"])
    return out


def main():
    setup_font()
    os.makedirs(OUT, exist_ok=True)
    data = collect()
    stats = summarize(data)
    plot_side(data["left"], ZONES, "左肺  上 / 中 / 下 分布",
              os.path.join(OUT, "fig16_left_upper_middle_lower.png"))
    plot_side(data["right"], ZONES, "右肺  上 / 中 / 下 分布",
              os.path.join(OUT, "fig16_right_upper_middle_lower.png"))
    plot_side(data["left"], ["middle", "lower"], "左肺  中 / 下 分布",
              os.path.join(OUT, "fig17_left_middle_lower.png"))
    plot_side(data["right"], ["middle", "lower"], "右肺  中 / 下 分布",
              os.path.join(OUT, "fig17_right_middle_lower.png"))
    path = os.path.join(OUT, "zone_vertical_dist.json")
    with open(path, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
