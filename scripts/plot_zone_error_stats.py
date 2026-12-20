#!/usr/bin/env python3
"""Zone-level errors when location text is generated from the GT mask.

Also redraws centroid height distributions separately for left and right lungs.
PIL upright orientation, train split, same 3x2 / 1% rule as the text-free probe.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from plot_centroid_stats import (  # noqa: E402
    CSV_PATH,
    NAVY,
    ZONES,
    caption_to_bits,
    load_pair,
    named_zones,
    overlap_1d,
    setup_font,
    zone_pattern,
)
from plot_lung_relative_stats import CACHE_DIR, load_cache  # noqa: E402

SIDES = ["left", "right"]
ZONE_LABELS = [
    "左上",
    "右上",
    "左中",
    "右中",
    "左下",
    "右下",
]
AREA_FRAC = 0.01


def mask_to_bits_image(gt: np.ndarray, area_frac: float = AREA_FRAC) -> np.ndarray:
    h, w = gt.shape
    bits = np.zeros(6, dtype=np.float32)
    for zi in range(3):
        rows = gt[int(h * zi / 3) : int(h * (zi + 1) / 3), :]
        zone_area = max(rows.shape[0] * rows.shape[1], 1)
        for si in range(2):
            cols = rows[:, int(w * si / 2) : int(w * (si + 1) / 2)]
            if cols.sum() / zone_area > area_frac:
                bits[zi * 2 + si] = 1.0
    return bits


def occupy(inf: np.ndarray, region: np.ndarray, area_frac: float = AREA_FRAC) -> float:
    area = int(region.sum())
    if area <= 0:
        return 0.0
    return 1.0 if (inf & region).sum() / area > area_frac else 0.0


def mask_to_bits_lung(gt: np.ndarray, lungs: dict, area_frac: float = AREA_FRAC) -> np.ndarray:
    bits = np.zeros(6, dtype=np.float32)
    for si, side in enumerate(SIDES):
        lung = lungs[side]["lung"]
        ys = np.where(lung)[0]
        if ys.size == 0:
            continue
        top, bot = int(ys.min()), int(ys.max())
        span = max(bot - top + 1, 1)
        for zi in range(3):
            y0 = top + zi * span // 3
            y1 = top + (zi + 1) * span // 3 if zi < 2 else bot + 1
            region = lung.copy()
            region[:y0] = False
            region[y1:] = False
            bits[zi * 2 + si] = occupy(gt, region, area_frac)
    return bits


def mask_to_bits_cxas(gt: np.ndarray, lungs: dict, area_frac: float = AREA_FRAC) -> np.ndarray:
    bits = np.zeros(6, dtype=np.float32)
    for si, side in enumerate(SIDES):
        zones = lungs[side]["zones"]  # apical, upper, mid, base
        upper = zones[0] | zones[1]
        mid = zones[2]
        base = zones[3]
        bits[0 * 2 + si] = occupy(gt, upper, area_frac)
        bits[1 * 2 + si] = occupy(gt, mid, area_frac)
        bits[2 * 2 + si] = occupy(gt, base, area_frac)
    return bits


def bit_stats(cap: np.ndarray, pred: np.ndarray):
    out = []
    for i, name in enumerate(ZONE_LABELS):
        c = cap[:, i] > 0.5
        p = pred[:, i] > 0.5
        tp = int((c & p).sum())
        tn = int((~c & ~p).sum())
        fp = int((~c & p).sum())
        fn = int((c & ~p).sum())
        n = len(c)
        out.append(
            {
                "zone": name,
                "n": n,
                "caption_pos": int(c.sum()),
                "pred_pos": int(p.sum()),
                "acc": float((tp + tn) / n),
                "err": float((fp + fn) / n),
                "fp": fp,
                "fn": fn,
                "fp_rate": float(fp / n),
                "fn_rate": float(fn / n),
                "recall": float(tp / max(int(c.sum()), 1)),
                "precision": float(tp / max(int(p.sum()), 1)),
            }
        )
    return out


def pattern_confusion(cap_bits, pred_bits):
    labels = ["upper", "middle", "lower", "all", "multi", "none"]
    conf = {s: {a: {b: 0 for b in labels} for a in labels} for s in SIDES}
    for cb, pb in zip(cap_bits, pred_bits):
        for side in SIDES:
            ck = zone_pattern(named_zones(cb, side))
            pk = zone_pattern(named_zones(pb, side))
            if named_zones(cb, side) == []:
                ck = "none"
            if named_zones(pb, side) == []:
                pk = "none"
            conf[side][ck][pk] += 1
    return conf


def collect(df: pd.DataFrame, cache_dir: str):
    cap_bits = []
    pred_img = []
    pred_lung = []
    pred_cxas = []
    side_y = {side: {k: [] for k in ["upper", "middle", "lower"]} for side in SIDES}
    rel_y = {side: {k: [] for k in ["upper", "middle", "lower"]} for side in SIDES}
    scatter = {side: {k: [] for k in ["upper", "middle", "lower"]} for side in SIDES}
    heat = None
    for _, row in df.iterrows():
        _, gt = load_pair(row.Image)
        if heat is None:
            heat = np.zeros_like(gt, dtype=np.float32)
        heat += gt.astype(np.float32)
        lungs = load_cache(cache_dir, row.Image)
        cb = caption_to_bits(row.Description)
        cap_bits.append(cb)
        pred_img.append(mask_to_bits_image(gt))
        pred_lung.append(mask_to_bits_lung(gt, lungs))
        pred_cxas.append(mask_to_bits_cxas(gt, lungs))
        h, w = gt.shape
        for side in SIDES:
            key = zone_pattern(named_zones(cb, side))
            if key not in ("upper", "middle", "lower"):
                continue
            lung = lungs[side]["lung"]
            inf = gt & lung
            if inf.sum() < 20:
                half = np.zeros_like(gt)
                if side == "left":
                    half[:, : w // 2] = gt[:, : w // 2]
                else:
                    half[:, w // 2 :] = gt[:, w // 2 :]
                inf = half
            if inf.sum() < 20:
                continue
            ys, xs = np.where(inf)
            cy = float(ys.mean())
            side_y[side][key].append(cy / h)
            scatter[side][key].append((float(xs.mean()), cy))
            if lung.any():
                ly = np.where(lung)[0]
                top, bot = float(ly.min()), float(ly.max())
                if bot > top:
                    rel_y[side][key].append((cy - top) / (bot - top))
    n = max(len(df), 1)
    return {
        "cap": np.stack(cap_bits),
        "img": np.stack(pred_img),
        "lung": np.stack(pred_lung),
        "cxas": np.stack(pred_cxas),
        "side_y": side_y,
        "rel_y": rel_y,
        "scatter": scatter,
        "heat": heat / n,
    }


def summarize(data):
    cap = data["cap"]
    methods = {}
    for name in ("img", "lung", "cxas"):
        pred = data[name]
        bit_acc = float((cap == pred).mean())
        exact = float((cap == pred).all(1).mean())
        methods[name] = {
            "bit_acc": bit_acc,
            "exact": exact,
            "zones": bit_stats(cap, pred),
            "pattern": pattern_confusion(cap, pred),
        }
    side_overlap = {}
    for side in SIDES:
        side_overlap[side] = {
            "img_middle_lower": overlap_1d(data["side_y"][side]["middle"], data["side_y"][side]["lower"])
            if data["side_y"][side]["middle"] and data["side_y"][side]["lower"]
            else None,
            "rel_middle_lower": overlap_1d(data["rel_y"][side]["middle"], data["rel_y"][side]["lower"])
            if data["rel_y"][side]["middle"] and data["rel_y"][side]["lower"]
            else None,
            "img_y_mean": {
                k: float(np.mean(data["side_y"][side][k])) if data["side_y"][side][k] else None
                for k in ["upper", "middle", "lower"]
            },
            "rel_y_mean": {
                k: float(np.mean(data["rel_y"][side][k])) if data["rel_y"][side][k] else None
                for k in ["upper", "middle", "lower"]
            },
            "n": {k: len(data["side_y"][side][k]) for k in ["upper", "middle", "lower"]},
        }
    ranked = sorted(methods["img"]["zones"], key=lambda z: -z["err"])
    return {
        "n": int(cap.shape[0]),
        "methods": methods,
        "hardest_img": ranked,
        "side_overlap": side_overlap,
    }


def plot_occupancy(stats, out_path: str):
    zones = stats["methods"]["img"]["zones"]
    n = stats["n"]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    x = np.arange(len(zones))
    w = 0.38
    cap = [z["caption_pos"] / n for z in zones]
    pred = [z["pred_pos"] / n for z in zones]
    ax.bar(x - w / 2, cap, w, color="#1f77b4", label="caption 写了该区")
    ax.bar(x + w / 2, pred, w, color="#d32f2f", label="从 mask 生成了该区")
    ax.set_xticks(x)
    ax.set_xticklabels([z["zone"] for z in zones])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("占全部样本的比例")
    ax.set_title("各区出现频率：caption vs 从 GT mask 生成", fontsize=12, color=NAVY)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_pattern_confusion(stats, out_path: str):
    labels = ["upper", "middle", "lower", "all", "multi", "none"]
    tick = ["上", "中", "下", "全肺", "多区", "无"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8), constrained_layout=True)
    im = None
    for ax, side, title in zip(axes, ["left", "right"], ["左肺", "右肺"]):
        conf = stats["methods"]["img"]["pattern"][side]
        mat = np.zeros((6, 6), dtype=np.float64)
        raw = np.zeros((6, 6), dtype=np.int32)
        for i, a in enumerate(labels):
            tot = max(sum(conf[a].values()), 1)
            for j, b in enumerate(labels):
                raw[i, j] = conf[a][b]
                mat[i, j] = conf[a][b] / tot
        im = ax.imshow(mat, cmap="YlOrRd", vmin=0, vmax=1)
        for i in range(6):
            for j in range(6):
                if raw[i, j] == 0:
                    continue
                color = "white" if mat[i, j] >= 0.45 else "black"
                ax.text(j, i, "%d\n%.0f%%" % (raw[i, j], 100 * mat[i, j]),
                        ha="center", va="center", fontsize=7.5, color=color)
        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        ax.set_xticklabels(tick)
        ax.set_yticklabels(tick)
        ax.set_xlabel("从 mask 生成")
        ax.set_ylabel("caption")
        ax.set_title(title, fontsize=12, color=NAVY)
    fig.colorbar(im, ax=axes, fraction=0.046, pad=0.04, label="该行 caption 中的比例")
    fig.suptitle("caption 写的方位  →  从 GT mask 生成的方位", fontsize=12, color=NAVY)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_zone_err(stats, out_path: str):
    zones = stats["methods"]["img"]["zones"]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    x = np.arange(len(zones))
    fp = [z["fp_rate"] for z in zones]
    fn = [z["fn_rate"] for z in zones]
    ax.bar(x, fn, color="#d32f2f", label="漏报  caption有、生成无")
    ax.bar(x, fp, bottom=fn, color="#e09f3e", label="多报  caption无、生成有")
    for i, z in enumerate(zones):
        ax.text(i, z["err"] + 0.01, "%.0f%%" % (100 * z["err"]), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([z["zone"] for z in zones])
    ax.set_ylim(0, max(z["err"] for z in zones) + 0.12)
    ax.set_ylabel("误判比例")
    ax.set_title("从 GT mask 生成方位文本：各区误判", fontsize=12, color=NAVY)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_scatter_lr(data, out_path: str):
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.2))
    vmax = np.percentile(data["heat"], 99.5)
    titles = {"upper": "upper", "middle": "middle", "lower": "lower"}
    side_name = {"left": "左肺", "right": "右肺"}
    colors = {"left": "#00bcd4", "right": "#f0c000"}
    for r, side in enumerate(SIDES):
        for c, key in enumerate(["upper", "middle", "lower"]):
            ax = axes[r, c]
            ax.imshow(data["heat"], cmap="gray", vmin=0, vmax=vmax)
            pts = np.array(data["scatter"][side][key])
            if len(pts):
                ax.scatter(pts[:, 0], pts[:, 1], s=12, c=colors[side], alpha=0.5, linewidths=0)
            ax.axhline(224 / 3, color="white", lw=0.6, alpha=0.7)
            ax.axhline(2 * 224 / 3, color="white", lw=0.6, alpha=0.7)
            ax.axvline(112, color="white", lw=0.5, alpha=0.5)
            ax.set_xlim(0, 223)
            ax.set_ylim(223, 0)
            ax.set_title("%s  %s  n=%d" % (side_name[side], titles[key], len(pts)), fontsize=11, color=NAVY)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("左右肺分开：caption 写 upper / middle / lower 时的感染中心", fontsize=12, color=NAVY)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def _hist_panel(ax, data, xlabel, title):
    bins = np.linspace(0, 1, 25)
    colors = {"upper": "#1f77b4", "middle": "#e09f3e", "lower": "#d32f2f"}
    for key in ["upper", "middle", "lower"]:
        ys = np.asarray(data[key], dtype=np.float64)
        if ys.size == 0:
            continue
        ax.hist(ys, bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=colors[key],
                label="%s  均值 %.2f" % (key, ys.mean()))
        ax.hist(ys, bins=bins, density=True, histtype="step", color=colors[key], lw=1.6)
    ax.axvline(1 / 3, color="gray", ls="--", lw=1)
    ax.axvline(2 / 3, color="gray", ls="--", lw=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=12, color=NAVY)
    ax.legend(frameon=False, fontsize=8)


def plot_hist_lr(data, out_path: str):
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2), sharey=True)
    _hist_panel(axes[0, 0], data["side_y"]["left"], "图像高度  0顶 1底", "左肺  图像高度")
    _hist_panel(axes[0, 1], data["side_y"]["right"], "图像高度  0顶 1底", "右肺  图像高度")
    _hist_panel(axes[1, 0], data["rel_y"]["left"], "肺内相对高度  0肺尖 1肺底", "左肺  肺内相对高度")
    _hist_panel(axes[1, 1], data["rel_y"]["right"], "肺内相对高度  0肺尖 1肺底", "右肺  肺内相对高度")
    axes[0, 0].set_ylabel("密度")
    axes[1, 0].set_ylabel("密度")
    fig.suptitle("middle 与 lower 的中心高度：左右肺分开", fontsize=12, color=NAVY)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=os.path.join(ROOT, "experiments/centroid_viz"))
    parser.add_argument("--cache_dir", default=CACHE_DIR)
    parser.add_argument("--from_json", default="")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    setup_font()

    json_path = os.path.join(args.out_dir, "zone_error_stats.json")
    if args.from_json:
        with open(args.from_json) as f:
            stats = json.load(f)
        plot_zone_err(stats, os.path.join(args.out_dir, "fig7_zone_error.png"))
        plot_occupancy(stats, os.path.join(args.out_dir, "fig8_zone_occupancy.png"))
        plot_pattern_confusion(stats, os.path.join(args.out_dir, "fig9_pattern_confusion.png"))
        print("wrote", args.out_dir)
        return

    df = pd.read_csv(CSV_PATH)
    data = collect(df, args.cache_dir)
    stats = summarize(data)
    plot_zone_err(stats, os.path.join(args.out_dir, "fig7_zone_error.png"))
    plot_occupancy(stats, os.path.join(args.out_dir, "fig8_zone_occupancy.png"))
    plot_pattern_confusion(stats, os.path.join(args.out_dir, "fig9_pattern_confusion.png"))
    plot_scatter_lr(data, os.path.join(args.out_dir, "fig3_side_centroids_lr.png"))
    plot_hist_lr(data, os.path.join(args.out_dir, "fig4_y_hist_lr.png"))

    json_path = os.path.join(args.out_dir, "zone_error_stats.json")
    with open(json_path, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: stats[k] for k in ["n", "hardest_img", "side_overlap"]}, indent=2, ensure_ascii=False))
    for name in ("img", "lung", "cxas"):
        m = stats["methods"][name]
        print(name, "bit_acc", round(m["bit_acc"], 4), "exact", round(m["exact"], 4))
    print("wrote", args.out_dir)


if __name__ == "__main__":
    main()
