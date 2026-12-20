#!/usr/bin/env python3
"""Left/right combo of all infection masks, without zone labels."""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from plot_centroid_stats import CSV_PATH, NAVY, load_pair, setup_font  # noqa: E402
from plot_error_vs_height import side_centroid  # noqa: E402
from plot_lung_relative_stats import CACHE_DIR, load_cache, lung_rel_y  # noqa: E402
from plot_zone_problem_combo import H, W, crop_box  # noqa: E402

OUT = os.path.join(ROOT, "experiments/paper_figures")
SIDES = ("left", "right")
COLOR = "#0072B2"


def modes_of(a):
    grid = np.linspace(0, 1, 400)
    kde = gaussian_kde(a)(grid)
    out = []
    for i in range(2, len(grid) - 2):
        if kde[i] > kde[i - 1] and kde[i] > kde[i + 1] and kde[i] > 0.35 * kde.max():
            out.append(float(grid[i]))
    return out


def collect():
    df = pd.read_csv(CSV_PATH)
    lung_sum = {s: np.zeros((H, W), dtype=np.float64) for s in SIDES}
    lung_n = {s: 0 for s in SIDES}
    inf_sum = {s: np.zeros((H, W), dtype=np.float64) for s in SIDES}
    inf_n = {s: 0 for s in SIDES}
    cy = {s: [] for s in SIDES}
    for _, row in df.iterrows():
        _, gt = load_pair(row.Image)
        lungs = load_cache(CACHE_DIR, row.Image)
        for side in SIDES:
            lung = lungs[side]["lung"]
            if lung.any():
                lung_sum[side] += lung.astype(np.float64)
                lung_n[side] += 1
            got = side_centroid(gt, lung, side)
            if got is None or not lung.any():
                continue
            _, inf = got
            inf_sum[side] += inf.astype(np.float64)
            inf_n[side] += 1
            rel = lung_rel_y(float(np.where(inf)[0].mean()), lung)
            if rel is not None:
                cy[side].append(float(rel))
    lungs = {s: lung_sum[s] / max(lung_n[s], 1) for s in SIDES}
    heat = np.maximum(
        inf_sum["left"] / max(inf_n["left"], 1),
        inf_sum["right"] / max(inf_n["right"], 1),
    )
    cy = {s: np.asarray(cy[s], dtype=np.float64) for s in SIDES}
    return lungs, heat, cy, inf_n


def plot_side(ax, cy, kdes, side, grow_left, lim, grid):
    dens = kdes[side]
    x = -dens if grow_left else dens
    ax.fill_betweenx(grid, 0, x, color=COLOR, alpha=0.22)
    ax.plot(x, grid, color=COLOR, lw=1.8)
    for y in (1 / 3, 2 / 3):
        ax.axhline(y, color="#888888", lw=0.8, ls=":")
    ax.set_xlim((-lim, 0) if grow_left else (0, lim))
    ax.set_ylim(1.0, 0.0)
    ax.set_xlabel("Density", fontsize=9)
    md = modes_of(cy[side])
    mode_txt = " / ".join("%.2f" % m for m in md) if md else "n/a"
    ax.set_title(
        "%s\nn %d    med. %.2f    modes %s"
        % (
            "Left lung" if side == "left" else "Right lung",
            len(cy[side]),
            float(np.median(cy[side])),
            mode_txt,
        ),
        fontsize=10,
        color=NAVY,
    )
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
    ax.spines["top"].set_visible(False)
    ax.tick_params(length=3, width=0.6, labelsize=8, colors="#333333")
    for spine in ax.spines.values():
        spine.set_color("#666666")
        spine.set_linewidth(0.6)
    if grow_left:
        ax.spines["right"].set_visible(False)
        ax.set_ylabel("Relative height in lung", fontsize=9)
    else:
        ax.spines["left"].set_visible(False)
        ax.spines["right"].set_visible(True)
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.set_ylabel("Relative height in lung", fontsize=9)


def main():
    setup_font()
    os.makedirs(OUT, exist_ok=True)
    lungs, heat, cy, inf_n = collect()
    fig = plt.figure(figsize=(12.4, 6.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 2.3, 1.25], wspace=0.08)
    grid = np.linspace(0, 1, 300)
    kdes = {s: gaussian_kde(cy[s])(grid) for s in SIDES}
    lim = 1.18 * max(kdes["left"].max(), kdes["right"].max(), 1.0)

    ax_l = fig.add_subplot(gs[0, 0])
    plot_side(ax_l, cy, kdes, "left", True, lim, grid)

    ax = fig.add_subplot(gs[0, 1])
    lung = np.clip(lungs["left"] + lungs["right"], 0, 1)
    box = crop_box(lungs)
    y0, y1, x0, x1 = box
    show = heat.copy()
    show[lung < 0.08] = np.nan
    cmap = LinearSegmentedColormap.from_list(
        "coolheat",
        ["#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#2171b5", "#0072B2"],
    )
    cmap.set_bad("#ffffff")
    vmax = float(np.nanpercentile(show, 99.5))
    ax.imshow(show[y0:y1, x0:x1], cmap=cmap, vmin=0.0, vmax=vmax, interpolation="nearest")
    ax.contour(lung[y0:y1, x0:x1], levels=[0.25], colors=["#8a8a8a"], linewidths=0.7)
    for side in SIDES:
        lm = lungs[side]
        ys = np.where(lm >= 0.20)[0]
        if ys.size == 0:
            continue
        top, bot = int(ys.min()), int(ys.max())
        for frac in (1 / 3, 2 / 3):
            y = int(round(top + frac * (bot - top)))
            xs = np.where(lm[min(max(y, 0), H - 1)] >= 0.15)[0]
            if xs.size:
                ax.plot([xs.min() - x0, xs.max() - x0], [y - y0, y - y0], color="#666666", lw=1.0, ls=":")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(
        "All infection masks, left / right separately\nLeft n %d    Right n %d" % (inf_n["left"], inf_n["right"]),
        fontsize=10,
        color=NAVY,
    )

    ax_r = fig.add_subplot(gs[0, 2])
    plot_side(ax_r, cy, kdes, "right", False, lim, grid)

    out = os.path.join(OUT, "fig24_all_infection_lr_combo.png")
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print("wrote", out)


if __name__ == "__main__":
    main()
