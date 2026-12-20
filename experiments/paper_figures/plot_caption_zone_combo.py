#!/usr/bin/env python3
"""One combined figure: upper separates, middle and lower overlap."""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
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

OUT = os.path.join(ROOT, "experiments/paper_figures")
SIDES = ["left", "right"]
ZONES = ["upper", "middle", "lower"]
COLORS = {"upper": "#0072B2", "middle": "#009E73", "lower": "#D55E00"}
ZONE_EN = {"upper": "Upper", "middle": "Middle", "lower": "Lower"}
SIDE_EN = {"left": "Left lung", "right": "Right lung"}
H = W = 224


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
        bits = caption_to_bits(row.Description)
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


def _cmap(hex_color):
    return LinearSegmentedColormap.from_list("z", ["#ffffff00", hex_color])


def _hex_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float64) / 255.0


def lung_span(lung, thr=0.20):
    ys = np.where(lung >= thr)[0]
    if ys.size == 0:
        return 0.0, float(H - 1)
    return float(ys.min()), float(ys.max())


def crop_box(lungs, pad=10, thr=0.15):
    lung = np.clip(lungs["left"] + lungs["right"], 0, 1)
    ys, xs = np.where(lung >= thr)
    y0 = max(int(ys.min()) - pad, 0)
    y1 = min(int(ys.max()) + pad + 1, H)
    x0 = max(int(xs.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad + 1, W)
    return y0, y1, x0, x1


def overlay_both(lungs, atlas):
    lung = np.clip(lungs["left"] + lungs["right"], 0, 1)
    base = np.clip(lung / max(lung.max(), 1e-6), 0, 1)
    rgb = np.ones((H, W, 3), dtype=np.float64)
    rgb -= 0.10 * base[..., None]
    for zone in ("lower", "middle", "upper"):
        dens = np.maximum(atlas[("left", zone)], atlas[("right", zone)])
        dens = np.clip(dens, 0, 1)
        alpha = (dens ** 0.55) * 0.40
        color = _hex_rgb(COLORS[zone])
        rgb = rgb * (1.0 - alpha[..., None]) + color * alpha[..., None]
    return np.clip(rgb, 0, 1)


def draw_zone_borders(ax, atlas, box, level=0.40):
    y0, y1, x0, x1 = box
    for side in SIDES:
        for zone in ZONES:
            dens = gaussian_filter(np.clip(atlas[(side, zone)][y0:y1, x0:x1], 0, 1), 1.2)
            if dens.max() < level:
                continue
            ax.contour(dens, levels=[level], colors=[COLORS[zone]], linewidths=1.6)


def _clean_spines(ax, keep_right=False):
    ax.spines["top"].set_visible(False)
    if keep_right:
        ax.spines["left"].set_visible(False)
        ax.spines["right"].set_visible(True)
    else:
        ax.spines["right"].set_visible(False)
    ax.tick_params(length=3, width=0.6, labelsize=8, colors="#333333")
    for spine in ax.spines.values():
        spine.set_color("#666666")
        spine.set_linewidth(0.6)


def side_peak(ys, side):
    grid = np.linspace(0, 1, 300)
    peak = 0.0
    for zone in ZONES:
        vals = np.asarray(ys[side][zone], dtype=np.float64)
        if vals.size < 5 or np.std(vals) < 1e-6:
            continue
        peak = max(peak, float(gaussian_kde(vals)(grid).max()))
    return peak


def plot_side_dist(ax, ys, side, grow_left, lim):
    grid = np.linspace(0, 1, 300)
    for zone in ZONES:
        vals = np.asarray(ys[side][zone], dtype=np.float64)
        if vals.size < 5 or np.std(vals) < 1e-6:
            continue
        dens = gaussian_kde(vals)(grid)
        x = -dens if grow_left else dens
        ax.fill_betweenx(grid, 0, x, color=COLORS[zone], alpha=0.22)
        ax.plot(x, grid, color=COLORS[zone], lw=1.8)
    ov = overlap_1d(ys[side]["middle"], ys[side]["lower"])
    ax.set_xlim((-lim, 0) if grow_left else (0, lim))
    ax.set_ylim(1.0, 0.0)
    ax.set_xlabel("Density", fontsize=9)
    med = {z: np.median(ys[side][z]) for z in ZONES if ys[side][z]}
    ax.set_title(
        "%s\nOverlap %.2f    med. %.2f / %.2f / %.2f"
        % (SIDE_EN[side], ov, med["upper"], med["middle"], med["lower"]),
        fontsize=10,
        color=NAVY,
    )
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
    if grow_left:
        ax.set_ylabel("Relative height in lung", fontsize=9)
        _clean_spines(ax, keep_right=False)
    else:
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.set_ylabel("Relative height in lung", fontsize=9)
        _clean_spines(ax, keep_right=True)


def plot_combo(atlas, n, lungs, ys, out_path):
    box = crop_box(lungs)
    y0, y1, x0, x1 = box
    fig = plt.figure(figsize=(12.4, 6.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 2.3, 1.25], wspace=0.08)

    lim = 1.18 * max(side_peak(ys, "left"), side_peak(ys, "right"), 1.0)
    ax_l = fig.add_subplot(gs[0, 0])
    plot_side_dist(ax_l, ys, "left", grow_left=True, lim=lim)

    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(overlay_both(lungs, atlas)[y0:y1, x0:x1])
    draw_zone_borders(ax, atlas, box)
    lung = np.clip(lungs["left"] + lungs["right"], 0, 1)[y0:y1, x0:x1]
    ax.contour(lung, levels=[0.25], colors=["#7A7A7A"], linewidths=0.7)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(
        "Left:  upper %d,  middle %d,  lower %d\nRight:  upper %d,  middle %d,  lower %d"
        % (
            n[("left", "upper")], n[("left", "middle")], n[("left", "lower")],
            n[("right", "upper")], n[("right", "middle")], n[("right", "lower")],
        ),
        fontsize=10,
        color=NAVY,
    )

    ax_r = fig.add_subplot(gs[0, 2])
    plot_side_dist(ax_r, ys, "right", grow_left=False, lim=lim)

    fig.legend(
        handles=[plt.Line2D([0], [0], color=COLORS[z], lw=2.0, label=ZONE_EN[z]) for z in ZONES],
        frameon=False, fontsize=9, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02),
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()


def main():
    setup_font()
    os.makedirs(OUT, exist_ok=True)
    atlas, n, lungs, ys = collect()
    out = os.path.join(OUT, "fig18_caption_zone_combo.png")
    plot_combo(atlas, n, lungs, ys, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
