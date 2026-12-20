#!/usr/bin/env python3
"""Compare discrete zone text with density-weighted zone maps.

Also redraws centroid distributions as violins and overlay joint plots.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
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

OUT = os.path.join(ROOT, "experiments/centroid_viz")
SIDES = ["left", "right"]
ZONES = ["upper", "middle", "lower"]
H = W = 224


def zone_box(side: str, zone: str) -> np.ndarray:
    m = np.zeros((H, W), dtype=bool)
    x0, x1 = (0, W // 2) if side == "left" else (W // 2, W)
    zi = ZONES.index(zone)
    y0, y1 = int(H * zi / 3), int(H * (zi + 1) / 3)
    m[y0:y1, x0:x1] = True
    return m


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(bool)
    b = b.astype(bool)
    inter = np.logical_and(a, b).sum()
    den = a.sum() + b.sum()
    return float(2.0 * inter / den) if den else 1.0


def soft_dice(prob: np.ndarray, gt: np.ndarray) -> float:
    p = prob.astype(np.float64)
    g = gt.astype(np.float64)
    den = p.sum() + g.sum()
    return float(2.0 * (p * g).sum() / den) if den else 1.0


def collect():
    df = pd.read_csv(CSV_PATH)
    recs = []
    atlas_sum = {(s, z): np.zeros((H, W), dtype=np.float64) for s in SIDES for z in ZONES}
    atlas_n = {(s, z): 0 for s in SIDES for z in ZONES}
    for _, row in df.iterrows():
        _, gt = load_pair(row.Image)
        lungs = load_cache(CACHE_DIR, row.Image)
        bits = caption_to_bits(row.Description)
        rec = {"image": row.Image, "gt": gt, "bits": bits, "sides": {}}
        for side in SIDES:
            named = named_zones(bits, side)
            key = zone_pattern(named)
            got = side_centroid(gt, lungs[side]["lung"], side)
            info = {"named": named, "pattern": key, "y": None, "x": None, "mid_mass": None}
            if got is not None:
                y, inf = got
                ys, xs = np.where(inf)
                info["y"] = y
                info["x"] = float(xs.mean()) / W
                info["mid_mass"] = mass_thirds(inf)[1]
                if key in ZONES:
                    atlas_sum[(side, key)] += inf.astype(np.float64)
                    atlas_n[(side, key)] += 1
            rec["sides"][side] = info
        recs.append(rec)
    atlas = {}
    for k, s in atlas_sum.items():
        n = max(atlas_n[k], 1)
        m = s / n
        if m.max() > 0:
            m = m / m.max()
        atlas[k] = m
    return recs, atlas, atlas_n


def prior_maps(bits, atlas):
    hard = np.zeros((H, W), dtype=bool)
    dens = np.zeros((H, W), dtype=np.float64)
    for side in SIDES:
        for zi in named_zones(bits, side):
            hard |= zone_box(side, ZONES[zi])
            dens += atlas[(side, ZONES[zi])]
    if dens.max() > 0:
        dens = dens / dens.max()
    return hard, dens


def evaluate(recs, atlas):
    hard_dice, dens_dice, cover = [], [], []
    dens_on_gt, dens_off_gt = [], []
    for rec in recs:
        gt = rec["gt"]
        if not gt.any():
            continue
        hard, dens = prior_maps(rec["bits"], atlas)
        hard_dice.append(dice(hard, gt))
        dens_dice.append(soft_dice(dens, gt))
        cover.append(float((gt & hard).sum() / gt.sum()))
        dens_on_gt.append(float(dens[gt].mean()) if gt.any() else 0.0)
        dens_off_gt.append(float(dens[~gt].mean()))
    # zone-map overlap: middle vs lower density
    overlap = {}
    for side in SIDES:
        a = atlas[(side, "middle")].ravel()
        b = atlas[(side, "lower")].ravel()
        num = np.minimum(a, b).sum()
        den = np.maximum(a, b).sum()
        overlap[side] = float(num / den) if den else None
    return {
        "n": len(hard_dice),
        "hard_zone_dice_mean": float(np.mean(hard_dice)),
        "density_soft_dice_mean": float(np.mean(dens_dice)),
        "gt_inside_hard_zones": float(np.mean(cover)),
        "density_on_gt": float(np.mean(dens_on_gt)),
        "density_off_gt": float(np.mean(dens_off_gt)),
        "middle_lower_density_overlap": overlap,
    }


def plot_atlas(atlas, atlas_n, out_path):
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 7.0))
    titles = {"upper": "upper", "middle": "middle", "lower": "lower"}
    side_name = {"left": "左肺", "right": "右肺"}
    for r, side in enumerate(SIDES):
        for c, zone in enumerate(ZONES):
            ax = axes[r, c]
            ax.imshow(atlas[(side, zone)], cmap="YlOrRd", vmin=0, vmax=1)
            ax.set_title("%s %s  n=%d" % (side_name[side], titles[zone], atlas_n[(side, zone)]),
                         fontsize=11, color=NAVY)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.axhline(H / 3, color="white", lw=0.6, alpha=0.7)
            ax.axhline(2 * H / 3, color="white", lw=0.6, alpha=0.7)
            ax.axvline(W / 2, color="white", lw=0.5, alpha=0.6)
    fig.suptitle("caption 只写该区时，感染灶的平均密度    白线=图像三等分", fontsize=12, color=NAVY)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def _violin(ax, groups, labels, colors, ylabel, title):
    data = [np.asarray(g, dtype=np.float64) for g in groups]
    parts = ax.violinplot(data, showmeans=False, showmedians=False, showextrema=False)
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_alpha(0.45)
        body.set_edgecolor(color)
    bp = ax.boxplot(data, widths=0.18, patch_artist=True, showfliers=False,
                    medianprops={"color": "black", "lw": 1.2})
    for patch in bp["boxes"]:
        patch.set_facecolor("white")
        patch.set_alpha(0.8)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, color=NAVY)
    ax.set_ylim(0, 1)


def plot_violins(recs, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4))
    colors = ["#1f77b4", "#e09f3e", "#d32f2f"]
    for col, side in enumerate(SIDES):
        ys = []
        ms = []
        for zone in ZONES:
            ys.append([r["sides"][side]["y"] for r in recs
                       if r["sides"][side]["pattern"] == zone and r["sides"][side]["y"] is not None])
            ms.append([r["sides"][side]["mid_mass"] for r in recs
                       if r["sides"][side]["pattern"] == zone and r["sides"][side]["mid_mass"] is not None])
        name = "左肺" if side == "left" else "右肺"
        _violin(axes[0, col], ys, ["upper", "middle", "lower"], colors,
                "中心高度  0顶 1底", "%s  感染中心高度" % name)
        axes[0, col].invert_yaxis()
        _violin(axes[1, col], ms, ["upper", "middle", "lower"], colors,
                "质量落在图像中三分之一的比例", "%s  中三分之一质量" % name)
    fig.suptitle("小提琴图 + 箱线：高度和中区质量", fontsize=13, color=NAVY)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def _kde(vals, grid):
    vals = np.asarray(vals, dtype=np.float64)
    if vals.size < 5 or np.std(vals) < 1e-6:
        return None
    return gaussian_kde(vals)(grid)


def _kde2d(x, y, xlim, ylim, n=90):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 8:
        return None
    xx, yy = np.meshgrid(np.linspace(xlim[0], xlim[1], n), np.linspace(ylim[0], ylim[1], n))
    zz = gaussian_kde(np.vstack([x, y]))(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    return xx, yy, zz


def overlay_joint(fig, outer, groups, xlim, ylim, xlabel, ylabel, title):
    gs = outer.subgridspec(2, 2, width_ratios=[1.0, 4.2], height_ratios=[1.0, 4.2],
                           wspace=0.04, hspace=0.04)
    ax_top = fig.add_subplot(gs[0, 1])
    ax_left = fig.add_subplot(gs[1, 0])
    ax = fig.add_subplot(gs[1, 1])
    # Draw the larger group first so the smaller middle cloud stays visible.
    for name, pts, color in groups:
        x = np.array([p[0] for p in pts]) * W
        y = np.array([p[1] for p in pts]) * H
        ax.scatter(x, y, s=5, c=color, alpha=0.08, linewidths=0, zorder=2)
        kde = _kde2d(x, y, xlim, ylim)
        if kde is not None:
            xx, yy, zz = kde
            levels = np.quantile(zz[zz > 0], [0.70, 0.88])
            ax.contour(xx, yy, zz, levels=levels, colors=[color], linewidths=1.3, zorder=4)
        if x.size:
            x0, x1 = np.percentile(x, [25, 75])
            y0, y1 = np.percentile(y, [25, 75])
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                   edgecolor=color, lw=2.0, zorder=5))
            ax.scatter([np.median(x)], [np.median(y)], s=36, c=color,
                       edgecolors="black", linewidths=0.6, zorder=6, marker="D")
        ax.plot([], [], color=color, lw=2.0, label="%s n=%d" % (name, len(pts)))
        ax_top.hist(x, bins=24, range=xlim, density=True, color=color, alpha=0.35)
        gx = np.linspace(xlim[0], xlim[1], 200)
        dx = _kde(x, gx)
        if dx is not None:
            ax_top.plot(gx, dx, color=color, lw=1.5)
        ax_left.hist(y, bins=24, range=ylim, density=True, orientation="horizontal",
                     color=color, alpha=0.35)
        gy = np.linspace(ylim[0], ylim[1], 200)
        dy = _kde(y, gy)
        if dy is not None:
            ax_left.plot(dy, gy, color=color, lw=1.5)
    ax.set_xlim(*xlim)
    ax.set_ylim(ylim[1], ylim[0])
    ax.set_xlabel(xlabel, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.axhline(H / 3, color="gray", lw=0.6, ls="--")
    ax.axhline(2 * H / 3, color="gray", lw=0.6, ls="--")
    ax_top.set_xlim(*xlim)
    ax_top.set_title(title, fontsize=12, color=NAVY)
    ax_top.axis("off")
    ax_left.set_ylim(ylim[1], ylim[0])
    ax_left.invert_xaxis()
    ax_left.set_ylabel(ylabel, fontsize=9)
    ax_left.tick_params(bottom=False, labelbottom=False)
    ax.tick_params(labelleft=False)


def plot_joint_overlay(recs, out_path):
    fig = plt.figure(figsize=(11.4, 5.6))
    outer = fig.add_gridspec(1, 2, wspace=0.22)
    for i, side in enumerate(SIDES):
        groups = []
        for zone, color in (("lower", "#d32f2f"), ("middle", "#e09f3e")):
            pts = [(r["sides"][side]["x"], r["sides"][side]["y"]) for r in recs
                   if r["sides"][side]["pattern"] == zone and r["sides"][side]["y"] is not None]
            groups.append((zone, pts, color))
        name = "左肺" if side == "left" else "右肺"
        xlim = (0, W // 2 + 8) if side == "left" else (W // 2 - 8, W)
        overlay_joint(fig, outer[i], groups, xlim, (20, 200),
                      "左右位置  像素", "上下位置  像素，上=肺尖", name)
    fig.suptitle("middle 与 lower：等高线 + 中间一半范围框 + 中位点", fontsize=13, color=NAVY)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def violin_stats(recs):
    out = {}
    for side in SIDES:
        out[side] = {}
        for zone in ZONES:
            ys = [r["sides"][side]["y"] for r in recs
                  if r["sides"][side]["pattern"] == zone and r["sides"][side]["y"] is not None]
            ms = [r["sides"][side]["mid_mass"] for r in recs
                  if r["sides"][side]["pattern"] == zone and r["sides"][side]["mid_mass"] is not None]
            a = np.asarray(ys, dtype=np.float64)
            b = np.asarray(ms, dtype=np.float64)
            out[side][zone] = {
                "n": int(a.size),
                "y_median": float(np.median(a)) if a.size else None,
                "y_q1": float(np.percentile(a, 25)) if a.size else None,
                "y_q3": float(np.percentile(a, 75)) if a.size else None,
                "mid_mass_median": float(np.median(b)) if b.size else None,
            }
    return out


def main():
    setup_font()
    os.makedirs(OUT, exist_ok=True)
    recs, atlas, atlas_n = collect()
    metrics = evaluate(recs, atlas)
    metrics["atlas_n"] = {"%s_%s" % k: int(v) for k, v in atlas_n.items()}
    metrics["violin"] = violin_stats(recs)
    plot_atlas(atlas, atlas_n, os.path.join(OUT, "fig13_zone_density_maps.png"))
    plot_violins(recs, os.path.join(OUT, "fig14_violin_height_mass.png"))
    plot_joint_overlay(recs, os.path.join(OUT, "fig15_joint_overlay.png"))
    path = os.path.join(OUT, "zone_density_guidance.json")
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
