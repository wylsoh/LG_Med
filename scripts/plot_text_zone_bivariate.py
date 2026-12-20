#!/usr/bin/env python3
"""Text-problem combo and caption-vs-location bivariate figures."""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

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
from plot_error_vs_height import side_centroid  # noqa: E402
from plot_lung_relative_stats import CACHE_DIR, load_cache, lung_rel_y, mass_in_thirds  # noqa: E402
from plot_zone_error_stats import (  # noqa: E402
    ZONE_LABELS,
    bit_stats,
    mask_to_bits_image,
    pattern_confusion,
)

OUT = os.path.join(ROOT, "experiments/centroid_viz")
SIDES = ["left", "right"]
SIDE_CN = {"left": "左肺", "right": "右肺"}
PATTERNS = ["upper", "middle", "lower", "all", "multi", "none"]
PAT_CN = ["上", "中", "下", "全肺", "多区", "无"]
ZONE_COLORS = ["#0072B2", "#009E73", "#D55E00"]
BIT_ACC_GATE = 0.83


def side_pattern(bits, side):
    named = named_zones(bits, side)
    if not named:
        return "none"
    return zone_pattern(named)


def collect():
    df = pd.read_csv(CSV_PATH)
    cap_bits, gen_bits = [], []
    rows = []
    for _, row in df.iterrows():
        _, gt = load_pair(row.Image)
        lungs = load_cache(CACHE_DIR, row.Image)
        cb = caption_to_bits(row.Description)
        pb = mask_to_bits_image(gt)
        cap_bits.append(cb)
        gen_bits.append(pb)
        for side in SIDES:
            rec = {
                "side": side,
                "cap": side_pattern(cb, side),
                "gen": side_pattern(pb, side),
                "y": None,
                "mass": None,
            }
            got = side_centroid(gt, lungs[side]["lung"], side)
            if got is not None:
                cy_img, inf = got
                lung = lungs[side]["lung"]
                if lung.any():
                    rec["y"] = lung_rel_y(cy_img * gt.shape[0], lung)
                    rec["mass"] = mass_in_thirds(inf, lung)
            rows.append(rec)
    cap = np.stack(cap_bits)
    gen = np.stack(gen_bits)
    return cap, gen, rows


def summarize(cap, gen, rows):
    zones = bit_stats(cap, gen)
    bit_acc = float((cap == gen).mean())
    exact = float((cap == gen).all(1).mean())
    conf = pattern_confusion(cap, gen)
    mass = {s: {p: [] for p in PATTERNS} for s in SIDES}
    ys = {s: {p: [] for p in PATTERNS} for s in SIDES}
    n_lower_as_mid = {s: 0 for s in SIDES}
    n_lower = {s: 0 for s in SIDES}
    for r in rows:
        s, p = r["side"], r["cap"]
        if r["cap"] == "lower":
            n_lower[s] += 1
            if r["gen"] == "middle":
                n_lower_as_mid[s] += 1
        if r["mass"] is not None:
            mass[s][p].append(r["mass"])
        if r["y"] is not None:
            ys[s][p].append(r["y"])
    mass_mean = {}
    y_med = {}
    for s in SIDES:
        mass_mean[s] = {}
        y_med[s] = {}
        for p in PATTERNS:
            arr = np.asarray(mass[s][p], dtype=np.float64)
            mass_mean[s][p] = arr.mean(0).tolist() if len(arr) else [None, None, None]
            y_med[s][p] = float(np.median(ys[s][p])) if ys[s][p] else None
    return {
        "n": int(cap.shape[0]),
        "bit_acc": bit_acc,
        "exact": exact,
        "zones": zones,
        "pattern": conf,
        "mass_mean": mass_mean,
        "y_median": y_med,
        "n_lower": n_lower,
        "n_lower_as_middle": n_lower_as_mid,
        "ys": ys,
    }


def plot_text_problem(stats, out_path):
    fig = plt.figure(figsize=(11.4, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.32, wspace=0.22)

    ax = fig.add_subplot(gs[0, 0])
    n = stats["n"]
    x = np.arange(6)
    w = 0.38
    cap = [z["caption_pos"] / n for z in stats["zones"]]
    pred = [z["pred_pos"] / n for z in stats["zones"]]
    ax.bar(x - w / 2, cap, w, color="#4C78A8", label="caption 写了该区")
    ax.bar(x + w / 2, pred, w, color="#E45756", label="从 mask 生成了该区")
    ax.set_xticks(x)
    ax.set_xticklabels(ZONE_LABELS)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("占全部样本的比例")
    ax.set_title("中肺被多写，下肺被少写", fontsize=12, color=NAVY)
    ax.legend(frameon=False, fontsize=8)

    ax = fig.add_subplot(gs[0, 1])
    fp = [z["fp_rate"] for z in stats["zones"]]
    fn = [z["fn_rate"] for z in stats["zones"]]
    ax.bar(x, fn, color="#d32f2f", label="漏报  caption有、生成无")
    ax.bar(x, fp, bottom=fn, color="#e09f3e", label="多报  caption无、生成有")
    for i, z in enumerate(stats["zones"]):
        ax.text(i, z["err"] + 0.012, "%.0f%%" % (100 * z["err"]), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(ZONE_LABELS)
    ax.set_ylim(0, 0.55)
    ax.set_ylabel("误判比例")
    ax.set_title(
        "位一致 %.1f%%，低于可用门槛 %.0f%%" % (100 * stats["bit_acc"], 100 * BIT_ACC_GATE),
        fontsize=12,
        color=NAVY,
    )
    ax.legend(frameon=False, fontsize=8)

    im = None
    for col, side in enumerate(SIDES):
        ax = fig.add_subplot(gs[1, col])
        conf = stats["pattern"][side]
        mat = np.zeros((6, 6), dtype=np.float64)
        raw = np.zeros((6, 6), dtype=np.int32)
        for i, a in enumerate(PATTERNS):
            tot = max(sum(conf[a].values()), 1)
            for j, b in enumerate(PATTERNS):
                raw[i, j] = conf[a][b]
                mat[i, j] = conf[a][b] / tot
        im = ax.imshow(mat, cmap="YlOrRd", vmin=0, vmax=1)
        for i in range(6):
            for j in range(6):
                if raw[i, j] == 0:
                    continue
                color = "white" if mat[i, j] >= 0.45 else "black"
                ax.text(j, i, "%d\n%.0f%%" % (raw[i, j], 100 * mat[i, j]),
                        ha="center", va="center", fontsize=7.2, color=color)
        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        ax.set_xticklabels(PAT_CN)
        ax.set_yticklabels(PAT_CN)
        ax.set_xlabel("从 mask 生成")
        ax.set_ylabel("caption")
        n_l = stats["n_lower"][side]
        n_m = stats["n_lower_as_middle"][side]
        ax.set_title(
            "%s    caption下 → 生成中  %d/%d" % (SIDE_CN[side], n_m, n_l),
            fontsize=12,
            color=NAVY,
        )
        ax.add_patch(plt.Rectangle((0.5, 1.5), 1, 1, fill=False, edgecolor="#1F3A5F", lw=1.8))

    fig.colorbar(im, ax=fig.axes[2:], fraction=0.046, pad=0.04, label="该行 caption 中的比例")
    fig.suptitle("文本问题：caption 方位和 mask 区位对不上", fontsize=14, color=NAVY, y=0.98)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def _row_heat(ys_by_pat, bins):
    mat = np.zeros((len(PATTERNS), len(bins) - 1), dtype=np.float64)
    ns = []
    for i, p in enumerate(PATTERNS):
        vals = np.asarray(ys_by_pat[p], dtype=np.float64)
        ns.append(int(vals.size))
        if vals.size:
            hist, _ = np.histogram(vals, bins=bins, density=True)
            mat[i] = hist
            if mat[i].max() > 0:
                mat[i] /= mat[i].max()
    return mat, ns


def plot_bivariate(stats, out_path):
    fig = plt.figure(figsize=(11.6, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.32, wspace=0.28)
    bins = np.linspace(0, 1, 21)
    im = None
    heat_axes = []
    legend_handles = None
    for col, side in enumerate(SIDES):
        ax = fig.add_subplot(gs[0, col])
        heat_axes.append(ax)
        mat, ns = _row_heat(stats["ys"][side], bins)
        im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1,
                       extent=[0, 1, 5.5, -0.5], interpolation="nearest")
        ax.set_yticks(range(6))
        ax.set_yticklabels(["%s  n=%d" % (PAT_CN[i], ns[i]) for i in range(6)])
        ax.set_xlim(0, 1)
        ax.set_xlabel("肺内上下相对位置    0=肺尖    1=肺底")
        ax.set_title("%s    caption 区位 × 感染中心高度" % SIDE_CN[side], fontsize=12, color=NAVY)
        ax.axvline(1 / 3, color="gray", ls="--", lw=0.8)
        ax.axvline(2 / 3, color="gray", ls="--", lw=0.8)

        ax = fig.add_subplot(gs[1, col])
        x = np.arange(len(PATTERNS))
        bottom = np.zeros(len(PATTERNS))
        labels = ["肺上三分之一", "肺中三分之一", "肺下三分之一"]
        for k in range(3):
            vals = []
            for p in PATTERNS:
                m = stats["mass_mean"][side][p][k]
                vals.append(0.0 if m is None else m)
            vals = np.asarray(vals)
            ax.bar(x, vals, bottom=bottom, color=ZONE_COLORS[k], width=0.72)
            bottom += vals
        legend_handles = [Patch(facecolor=ZONE_COLORS[k], label=labels[k]) for k in range(3)]
        ax.set_xticks(x)
        ax.set_xticklabels(PAT_CN)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("感染质量占比")
        ax.set_xlabel("caption 写的区位")
        ax.set_title("%s    caption 区位 × 肺内质量分布" % SIDE_CN[side], fontsize=12, color=NAVY)

    fig.colorbar(im, ax=heat_axes, fraction=0.046, pad=0.04, label="该行内相对密度")
    fig.legend(handles=legend_handles, frameon=False, fontsize=9,
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("文本与区位：caption 写中/下时，落点叠在同一高度", fontsize=14, color=NAVY, y=0.98)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def main():
    setup_font()
    os.makedirs(OUT, exist_ok=True)
    cap, gen, rows = collect()
    stats = summarize(cap, gen, rows)
    p1 = os.path.join(OUT, "fig19_text_problem.png")
    p2 = os.path.join(OUT, "fig20_text_zone_bivariate.png")
    plot_text_problem(stats, p1)
    plot_bivariate(stats, p2)
    dump = {k: stats[k] for k in stats if k != "ys"}
    dump["n_with_y"] = {
        s: {p: len(stats["ys"][s][p]) for p in PATTERNS} for s in SIDES
    }
    with open(os.path.join(OUT, "text_zone_bivariate.json"), "w") as f:
        json.dump(dump, f, indent=2, ensure_ascii=False)
    print("bit_acc", round(stats["bit_acc"], 4), "exact", round(stats["exact"], 4))
    print("lower_as_middle", stats["n_lower_as_middle"], "/", stats["n_lower"])
    print("wrote", p1)
    print("wrote", p2)


if __name__ == "__main__":
    main()
