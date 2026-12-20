#!/usr/bin/env python3
"""QaTa GT mask centroid statistics for the progress PPT.

Reads upright PIL images/masks, writes figures and a JSON summary.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = "/root/autodl-tmp/data/QaTa-COV19-v2/Train"
CSV_PATH = os.path.join(ROOT, "data/prompt_gran/train_location.csv")
ZONES = ["upper", "middle", "lower"]
SIDES = ["left", "right"]
NAVY = "#1F3A5F"

EXAMPLE_FILES = [
    ("mask_covid_231.png", "上肺", "upper left lung."),
    ("mask_covid_1043.png", "中肺", "middle left lung."),
    ("mask_covid_1007.png", "下肺", "lower left lung."),
    ("mask_covid_100.png", "双侧", "all left and all right"),
]


def setup_font():
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ]
    for path in candidates:
        if os.path.isfile(path):
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP"]
            break
    plt.rcParams["axes.unicode_minus"] = False


def caption_to_bits(cap: str) -> np.ndarray:
    c = str(cap).lower()
    bits = np.zeros(6, dtype=np.float32)
    for side in SIDES:
        for seg in re.split(r"and|,", c):
            if side not in seg:
                continue
            levels = []
            if "upper" in seg:
                levels.append("upper")
            if "middle" in seg:
                levels.append("middle")
            if "lower" in seg:
                levels.append("lower")
            if "all" in seg:
                levels = list(ZONES)
            for lv in levels:
                bits[ZONES.index(lv) * 2 + SIDES.index(side)] = 1.0
    return bits


def laterality(bits: np.ndarray) -> str:
    left = bits[[0, 2, 4]].sum() > 0
    right = bits[[1, 3, 5]].sum() > 0
    if left and right:
        return "bilat"
    if left:
        return "left"
    if right:
        return "right"
    return "none"


def named_zones(bits: np.ndarray, side: str):
    si = 0 if side == "left" else 1
    return [zi for zi in range(3) if bits[zi * 2 + si] > 0]


def zone_pattern(named):
    if named == [0]:
        return "upper"
    if named == [1]:
        return "middle"
    if named == [2]:
        return "lower"
    if named == [0, 1, 2]:
        return "all"
    return "multi"


def load_pair(mask_name: str):
    img = np.array(Image.open(os.path.join(DATA_ROOT, "Images", mask_name.replace("mask_", ""))))
    if img.ndim == 3:
        img = img[..., 0]
    gt = np.array(Image.open(os.path.join(DATA_ROOT, "GTs", mask_name))) > 127
    return img, gt


def centroid_xy(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean()), int(len(xs))


def n_components(mask: np.ndarray, min_area: int = 20) -> int:
    from scipy import ndimage

    lab, n = ndimage.label(mask)
    keep = 0
    for i in range(1, n + 1):
        if int((lab == i).sum()) >= min_area:
            keep += 1
    return keep


def overlap_1d(a, b, bins=20) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    lo = float(min(a.min(), b.min()))
    hi = float(max(a.max(), b.max()))
    ha, _ = np.histogram(a, bins=bins, range=(lo, hi), density=True)
    hb, _ = np.histogram(b, bins=bins, range=(lo, hi), density=True)
    width = (hi - lo) / bins
    return float(np.minimum(ha, hb).sum() * width)


def collect(df: pd.DataFrame):
    recs = []
    heat = None
    for _, row in df.iterrows():
        img, gt = load_pair(row.Image)
        if heat is None:
            heat = np.zeros_like(gt, dtype=np.float32)
        if not gt.any():
            continue
        heat += gt.astype(np.float32)
        bits = caption_to_bits(row.Description)
        h, w = gt.shape
        g = centroid_xy(gt)
        left = centroid_xy(gt[:, : w // 2])
        right = centroid_xy(gt[:, w // 2 :])
        if right is not None:
            right = (right[0] + w // 2, right[1], right[2])
        recs.append(
            {
                "image": row.Image,
                "caption": str(row.Description),
                "bits": bits,
                "lat": laterality(bits),
                "cx": g[0],
                "cy": g[1],
                "area": g[2],
                "left": left,
                "right": right,
                "ncc": n_components(gt),
                "h": h,
                "w": w,
                "gt": gt,
            }
        )
    return recs, heat / max(len(recs), 1)


def summarize(recs):
    n = len(recs)
    lat_counts = Counter(r["lat"] for r in recs)
    ncc = np.array([r["ncc"] for r in recs])

    uni_side_ok = 0
    uni_n = 0
    uni_cell_ok = 0
    for r in recs:
        if r["lat"] not in ("left", "right"):
            continue
        uni_n += 1
        x = r["cx"] / r["w"]
        uni_side_ok += int((r["lat"] == "left" and x < 0.5) or (r["lat"] == "right" and x >= 0.5))
        zi = min(2, int(r["cy"] / (r["h"] / 3.0)))
        si = 0 if r["cx"] < r["w"] / 2 else 1
        named = named_zones(r["bits"], r["lat"])
        side_ok = (si == 0 and r["lat"] == "left") or (si == 1 and r["lat"] == "right")
        uni_cell_ok += int(side_ok and zi in named)

    bilat = [r for r in recs if r["lat"] == "bilat"]
    bilat_dx = [abs(r["cx"] / r["w"] - 0.5) for r in bilat]
    bilat_mid = np.mean([0.42 <= r["cx"] / r["w"] <= 0.58 for r in bilat]) if bilat else 0.0

    side_y = {k: [] for k in ["upper", "middle", "lower", "all", "multi"]}
    lower_mass_mid = []
    lower_mass_low = []
    lower_mass_half = []
    for r in recs:
        gt = r["gt"]
        h, w = r["h"], r["w"]
        for side, cside in (("left", r["left"]), ("right", r["right"])):
            named = named_zones(r["bits"], side)
            key = zone_pattern(named)
            if cside is None or cside[2] < 20:
                continue
            side_y[key].append(cside[1] / h)
            if key == "lower":
                half = gt[:, : w // 2] if side == "left" else gt[:, w // 2 :]
                mass = half.sum(1).astype(np.float64)
                tot = max(mass.sum(), 1.0)
                cuts = [0, h // 3, 2 * h // 3, h]
                lower_mass_mid.append(mass[cuts[1] : cuts[2]].sum() / tot)
                lower_mass_low.append(mass[cuts[2] : cuts[3]].sum() / tot)
                lower_mass_half.append(mass[h // 2 :].sum() / tot)

    def ystat(key):
        a = np.asarray(side_y[key], dtype=np.float64)
        if a.size == 0:
            return {"n": 0}
        return {
            "n": int(a.size),
            "mean": float(a.mean()),
            "std": float(a.std()),
            "p10": float(np.percentile(a, 10)),
            "p50": float(np.median(a)),
            "p90": float(np.percentile(a, 90)),
        }

    stats = {
        "n": n,
        "laterality": {k: int(lat_counts[k]) for k in ["left", "right", "bilat", "none"]},
        "bilat_frac": float(lat_counts["bilat"] / n),
        "cc_ge2_frac": float((ncc >= 2).mean()),
        "cc_mean": float(ncc.mean()),
        "unilateral_n": uni_n,
        "unilateral_side_acc": float(uni_side_ok / max(uni_n, 1)),
        "unilateral_cell_acc": float(uni_cell_ok / max(uni_n, 1)),
        "bilat_n": len(bilat),
        "bilat_abs_dx_mean": float(np.mean(bilat_dx)) if bilat_dx else None,
        "bilat_center_band_frac": float(bilat_mid),
        "side_y": {k: ystat(k) for k in side_y},
        "overlap_upper_lower": overlap_1d(side_y["upper"], side_y["lower"]),
        "overlap_middle_lower": overlap_1d(side_y["middle"], side_y["lower"]),
        "overlap_upper_middle": overlap_1d(side_y["upper"], side_y["middle"]),
        "lower_mass_middle_third": float(np.mean(lower_mass_mid)),
        "lower_mass_lower_third": float(np.mean(lower_mass_low)),
        "lower_mass_lower_half": float(np.mean(lower_mass_half)),
    }
    return stats, side_y


def plot_examples(out_path: str):
    fig, axes = plt.subplots(2, 4, figsize=(12.0, 6.2))
    for i, (fn, title, cap) in enumerate(EXAMPLE_FILES):
        img, gt = load_pair(fn)
        axes[0, i].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[0, i].set_title(title, fontsize=13, color=NAVY)
        axes[0, i].axis("off")
        overlay = np.dstack([img, img, img]).astype(np.float32)
        overlay[gt] = overlay[gt] * 0.45 + np.array([220, 40, 40]) * 0.55
        axes[1, i].imshow(overlay.astype(np.uint8))
        h, w = gt.shape
        ys, xs = np.where(gt)
        for side, col in (("left", "#00bcd4"), ("right", "#f0c000")):
            half = gt[:, : w // 2] if side == "left" else gt[:, w // 2 :]
            if half.sum() < 20:
                continue
            yy, xx = np.where(half)
            sx = xx.mean() + (0 if side == "left" else w // 2)
            axes[1, i].scatter([sx], [yy.mean()], s=48, c=col, edgecolors="black", linewidths=0.6, zorder=3)
        axes[1, i].scatter([xs.mean()], [ys.mean()], s=38, c="white", marker="x", linewidths=1.6, zorder=4)
        axes[1, i].set_title(cap, fontsize=10)
        axes[1, i].axis("off")
    fig.suptitle("红=感染 mask    青=左肺中心    黄=右肺中心    白叉=整图中心", fontsize=12, color=NAVY)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_global(recs, bg, out_path: str):
    groups = {
        "left": [r for r in recs if r["lat"] == "left"],
        "right": [r for r in recs if r["lat"] == "right"],
        "bilat": [r for r in recs if r["lat"] == "bilat"],
    }
    titles = {
        "left": "单侧左  n=%d" % len(groups["left"]),
        "right": "单侧右  n=%d" % len(groups["right"]),
        "bilat": "双侧  n=%d" % len(groups["bilat"]),
    }
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.9))
    vmax = np.percentile(bg, 99.5)
    for ax, key in zip(axes, ["left", "right", "bilat"]):
        ax.imshow(bg, cmap="gray", vmin=0, vmax=vmax)
        pts = np.array([[r["cx"], r["cy"]] for r in groups[key]])
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=8, c="#d32f2f", alpha=0.35, linewidths=0)
            ax.scatter([pts[:, 0].mean()], [pts[:, 1].mean()], s=70, c="#f0c000", edgecolors="black", zorder=3)
        ax.axvline(112, color="white", lw=0.6, alpha=0.7)
        ax.axhline(224 / 3, color="white", lw=0.5, alpha=0.5)
        ax.axhline(2 * 224 / 3, color="white", lw=0.5, alpha=0.5)
        ax.set_xlim(0, 223)
        ax.set_ylim(223, 0)
        ax.set_title(titles[key], fontsize=12, color=NAVY)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("整张感染 mask 的中心点    黄点=该类平均位置", fontsize=12, color=NAVY)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_side_words(recs, bg, out_path: str):
    buckets = {"upper": [], "middle": [], "lower": []}
    for r in recs:
        for side, cside in (("left", r["left"]), ("right", r["right"])):
            key = zone_pattern(named_zones(r["bits"], side))
            if key not in buckets or cside is None or cside[2] < 20:
                continue
            buckets[key].append((cside[0], cside[1], side))
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.9))
    vmax = np.percentile(bg, 99.5)
    titles = {"upper": "caption 写 upper", "middle": "caption 写 middle", "lower": "caption 写 lower"}
    for ax, key in zip(axes, ["upper", "middle", "lower"]):
        ax.imshow(bg, cmap="gray", vmin=0, vmax=vmax)
        left = np.array([p[:2] for p in buckets[key] if p[2] == "left"])
        right = np.array([p[:2] for p in buckets[key] if p[2] == "right"])
        if len(left):
            ax.scatter(left[:, 0], left[:, 1], s=14, c="#00bcd4", alpha=0.55, linewidths=0)
        if len(right):
            ax.scatter(right[:, 0], right[:, 1], s=14, c="#f0c000", alpha=0.55, linewidths=0)
        ax.axhline(224 / 3, color="white", lw=0.7, alpha=0.8)
        ax.axhline(2 * 224 / 3, color="white", lw=0.7, alpha=0.8)
        ax.axvline(112, color="white", lw=0.6, alpha=0.6)
        ax.set_xlim(0, 223)
        ax.set_ylim(223, 0)
        ax.set_title("%s   n=%d" % (titles[key], len(buckets[key])), fontsize=12, color=NAVY)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("左右肺各自的感染中心    青=左肺    黄=右肺    白线=图像三等分", fontsize=12, color=NAVY)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_yhist(side_y, out_path: str):
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    bins = np.linspace(0, 1, 25)
    colors = {"upper": "#1f77b4", "middle": "#e09f3e", "lower": "#d32f2f"}
    for key in ["upper", "middle", "lower"]:
        ys = np.asarray(side_y[key], dtype=np.float64)
        ax.hist(ys, bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=colors[key],
                label="%s  均值 %.2f" % (key, ys.mean()))
        ax.hist(ys, bins=bins, density=True, histtype="step", color=colors[key], lw=1.6)
    ax.axvline(1 / 3, color="gray", ls="--", lw=1)
    ax.axvline(2 / 3, color="gray", ls="--", lw=1)
    ax.axvline(0.5, color="black", ls=":", lw=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("感染中心上下位置    0=图像顶部    1=图像底部")
    ax.set_ylabel("密度")
    ax.set_title("middle 与 lower 的中心高度重叠", fontsize=12, color=NAVY)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=os.path.join(ROOT, "experiments/centroid_viz"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    setup_font()

    df = pd.read_csv(CSV_PATH)
    recs, bg = collect(df)
    stats, side_y = summarize(recs)

    plot_examples(os.path.join(args.out_dir, "fig1_examples.png"))
    plot_global(recs, bg, os.path.join(args.out_dir, "fig2_global_centroids.png"))
    plot_side_words(recs, bg, os.path.join(args.out_dir, "fig3_side_centroids_by_word.png"))
    plot_yhist(side_y, os.path.join(args.out_dir, "fig4_y_hist.png"))

    json_path = os.path.join(args.out_dir, "centroid_stats.json")
    with open(json_path, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("wrote", args.out_dir)


if __name__ == "__main__":
    main()
