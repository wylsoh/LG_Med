#!/usr/bin/env python3
"""Joint plots for continuous centroid / mass distributions."""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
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
    setup_font,
    zone_pattern,
)
from plot_error_vs_height import mass_thirds, side_centroid  # noqa: E402
from plot_lung_relative_stats import CACHE_DIR, load_cache  # noqa: E402
from plot_zone_error_stats import mask_to_bits_image  # noqa: E402

OUT = os.path.join(ROOT, "experiments/centroid_viz")
SIDES = ["left", "right"]


def collect():
    df = pd.read_csv(CSV_PATH)
    rows = []
    for _, row in df.iterrows():
        _, gt = load_pair(row.Image)
        lungs = load_cache(CACHE_DIR, row.Image)
        cb = caption_to_bits(row.Description)
        pb = mask_to_bits_image(gt)
        h, w = gt.shape
        for side in SIDES:
            cap = zone_pattern(named_zones(cb, side))
            if cap not in ("middle", "lower"):
                continue
            gen = zone_pattern(named_zones(pb, side))
            got = side_centroid(gt, lungs[side]["lung"], side)
            if got is None:
                continue
            y, inf = got
            ys, xs = np.where(inf)
            thirds = mass_thirds(inf)
            rows.append(
                {
                    "side": side,
                    "cap": cap,
                    "gen": gen,
                    "x": float(xs.mean()) / w,
                    "y": y,
                    "mid_mass": thirds[1],
                }
            )
    return rows


def _kde_line(vals, grid):
    vals = np.asarray(vals, dtype=np.float64)
    if vals.size < 5 or np.std(vals) < 1e-6:
        return None
    kde = gaussian_kde(vals)
    dens = kde(grid)
    return dens


def joint_panel(fig, outer, x, y, xlim, ylim, xlabel, ylabel, title, color, invert_y=False):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    gs = outer.subgridspec(
        2, 2, width_ratios=[1.0, 4.0], height_ratios=[1.0, 4.0], wspace=0.05, hspace=0.05
    )
    ax_top = fig.add_subplot(gs[0, 1])
    ax_left = fig.add_subplot(gs[1, 0])
    ax = fig.add_subplot(gs[1, 1])

    ax.hist2d(x, y, bins=28, range=[xlim, ylim], cmap="YlOrRd", cmin=1)
    ax.set_xlim(*xlim)
    ax.set_ylim(*(ylim[::-1] if invert_y else ylim))
    ax.set_xlabel(xlabel, fontsize=9)
    ax.tick_params(labelsize=8)

    ax_top.hist(x, bins=28, range=xlim, density=True, color=color, alpha=0.45)
    gx = np.linspace(xlim[0], xlim[1], 200)
    dx = _kde_line(x, gx)
    if dx is not None:
        ax_top.plot(gx, dx, color=color, lw=1.6)
    ax_top.set_xlim(*xlim)
    ax_top.set_title(title, fontsize=11, color=NAVY, pad=6)
    ax_top.tick_params(left=False, labelleft=False, bottom=False, labelbottom=False)
    for sp in ax_top.spines.values():
        sp.set_visible(False)

    ax_left.hist(y, bins=28, range=ylim, density=True, orientation="horizontal", color=color, alpha=0.45)
    gy = np.linspace(ylim[0], ylim[1], 200)
    dy = _kde_line(y, gy)
    if dy is not None:
        ax_left.plot(dy, gy, color=color, lw=1.6)
    ax_left.set_ylim(*(ylim[::-1] if invert_y else ylim))
    ax_left.invert_xaxis()
    ax_left.set_ylabel(ylabel, fontsize=9)
    ax_left.tick_params(bottom=False, labelbottom=False, labelsize=8)
    for sp in ax_left.spines.values():
        sp.set_visible(False)
    ax.tick_params(labelleft=False)
    return ax


def plot_xy(rows, out_path):
    fig = plt.figure(figsize=(11.6, 9.6))
    outer = fig.add_gridspec(2, 2, wspace=0.22, hspace=0.28)
    specs = [
        (0, 0, "left", "middle", "#e09f3e", "左肺  caption 中"),
        (0, 1, "right", "middle", "#e09f3e", "右肺  caption 中"),
        (1, 0, "left", "lower", "#d32f2f", "左肺  caption 下"),
        (1, 1, "right", "lower", "#d32f2f", "右肺  caption 下"),
    ]
    for r, c, side, cap, color, title in specs:
        pts = [p for p in rows if p["side"] == side and p["cap"] == cap]
        joint_panel(
            fig,
            outer[r, c],
            [p["x"] for p in pts],
            [p["y"] for p in pts],
            (0, 1),
            (0, 1),
            "左右位置  0左 1右",
            "上下位置  0顶 1底",
            "%s  n=%d" % (title, len(pts)),
            color,
            invert_y=True,
        )
    fig.suptitle("感染中心联合分布：热力图 + 边际条形 + 密度曲线", fontsize=13, color=NAVY, y=0.98)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_y_mass(rows, out_path):
    fig = plt.figure(figsize=(11.6, 9.6))
    outer = fig.add_gridspec(2, 2, wspace=0.22, hspace=0.28)
    specs = [
        (0, 0, "left", "middle", "#e09f3e", "左肺  caption 下，生成成中"),
        (0, 1, "right", "middle", "#e09f3e", "右肺  caption 下，生成成中"),
        (1, 0, "left", "lower", "#6a1b9a", "左肺  caption 下，生成仍是下"),
        (1, 1, "right", "lower", "#6a1b9a", "右肺  caption 下，生成仍是下"),
    ]
    for r, c, side, gen, color, title in specs:
        pts = [p for p in rows if p["side"] == side and p["cap"] == "lower" and p["gen"] == gen]
        joint_panel(
            fig,
            outer[r, c],
            [p["y"] for p in pts],
            [p["mid_mass"] for p in pts],
            (0, 1),
            (0, 1),
            "中心高度  0顶 1底",
            "感染质量落在图像中三分之一的比例",
            "%s  n=%d" % (title, len(pts)),
            color,
            invert_y=False,
        )
    fig.suptitle("caption 写 lower：中心高度 vs 中三分之一质量", fontsize=13, color=NAVY, y=0.98)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def main():
    setup_font()
    os.makedirs(OUT, exist_ok=True)
    rows = collect()
    plot_xy(rows, os.path.join(OUT, "fig11_joint_centroid_xy.png"))
    plot_y_mass(rows, os.path.join(OUT, "fig12_joint_y_mass.png"))
    summary = {}
    for side in SIDES:
        for cap in ("middle", "lower"):
            pts = [p for p in rows if p["side"] == side and p["cap"] == cap]
            summary["%s_%s" % (side, cap)] = {
                "n": len(pts),
                "x_mean": float(np.mean([p["x"] for p in pts])) if pts else None,
                "y_mean": float(np.mean([p["y"] for p in pts])) if pts else None,
            }
        for gen in ("middle", "lower"):
            pts = [p for p in rows if p["side"] == side and p["cap"] == "lower" and p["gen"] == gen]
            summary["%s_lower_gen_%s" % (side, gen)] = {
                "n": len(pts),
                "y_mean": float(np.mean([p["y"] for p in pts])) if pts else None,
                "mid_mass_mean": float(np.mean([p["mid_mass"] for p in pts])) if pts else None,
            }
    path = os.path.join(OUT, "joint_centroid_stats.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
