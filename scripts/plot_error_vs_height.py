#!/usr/bin/env python3
"""Compare generated-location errors with infection-centroid height."""
from __future__ import annotations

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
    caption_to_bits,
    load_pair,
    named_zones,
    overlap_1d,
    setup_font,
    zone_pattern,
)
from plot_lung_relative_stats import CACHE_DIR, load_cache  # noqa: E402
from plot_zone_error_stats import mask_to_bits_image  # noqa: E402

SIDES = ["left", "right"]
OUT = os.path.join(ROOT, "experiments/centroid_viz")


def side_centroid(gt, lung, side):
    h, w = gt.shape
    inf = gt & lung
    if inf.sum() < 20:
        half = np.zeros_like(gt)
        if side == "left":
            half[:, : w // 2] = gt[:, : w // 2]
        else:
            half[:, w // 2 :] = gt[:, w // 2 :]
        inf = half
    if inf.sum() < 20:
        return None
    ys, xs = np.where(inf)
    return float(ys.mean()) / h, inf


def mass_thirds(inf):
    h = inf.shape[0]
    mass = inf.sum(1).astype(np.float64)
    tot = max(mass.sum(), 1.0)
    cuts = [0, h // 3, 2 * h // 3, h]
    return [float(mass[cuts[i] : cuts[i + 1]].sum() / tot) for i in range(3)]


def collect():
    df = pd.read_csv(CSV_PATH)
    rows = []
    for _, row in df.iterrows():
        _, gt = load_pair(row.Image)
        lungs = load_cache(CACHE_DIR, row.Image)
        cb = caption_to_bits(row.Description)
        pb = mask_to_bits_image(gt)
        for side in SIDES:
            cap = zone_pattern(named_zones(cb, side))
            if named_zones(cb, side) == []:
                cap = "none"
            gen = zone_pattern(named_zones(pb, side))
            if named_zones(pb, side) == []:
                gen = "none"
            got = side_centroid(gt, lungs[side]["lung"], side)
            if got is None:
                continue
            y, inf = got
            thirds = mass_thirds(inf)
            rows.append(
                {
                    "side": side,
                    "cap": cap,
                    "gen": gen,
                    "y": y,
                    "mid_mass": thirds[1],
                    "low_mass": thirds[2],
                    "ok": cap == gen,
                }
            )
    return rows


def summarize(rows):
    out = {}
    for side in SIDES:
        sub = [r for r in rows if r["side"] == side]
        lower = [r for r in sub if r["cap"] == "lower"]
        middle = [r for r in sub if r["cap"] == "middle"]
        lower_ok = [r["y"] for r in lower if r["gen"] == "lower"]
        lower_as_mid = [r["y"] for r in lower if r["gen"] == "middle"]
        lower_as_multi = [r["y"] for r in lower if r["gen"] == "multi"]
        mid_y = [r["y"] for r in middle]
        low_y = [r["y"] for r in lower]
        out[side] = {
            "n_middle": len(middle),
            "n_lower": len(lower),
            "n_lower_ok": len(lower_ok),
            "n_lower_as_middle": len(lower_as_mid),
            "n_lower_as_multi": len(lower_as_multi),
            "y_middle_mean": float(np.mean(mid_y)) if mid_y else None,
            "y_lower_mean": float(np.mean(low_y)) if low_y else None,
            "y_lower_ok_mean": float(np.mean(lower_ok)) if lower_ok else None,
            "y_lower_as_middle_mean": float(np.mean(lower_as_mid)) if lower_as_mid else None,
            "y_lower_as_multi_mean": float(np.mean(lower_as_multi)) if lower_as_multi else None,
            "overlap_middle_vs_lower": overlap_1d(mid_y, low_y) if mid_y and low_y else None,
            "overlap_middle_vs_lower_as_middle": overlap_1d(mid_y, lower_as_mid)
            if mid_y and lower_as_mid
            else None,
            "overlap_middle_vs_lower_ok": overlap_1d(mid_y, lower_ok) if mid_y and lower_ok else None,
            "lower_as_middle_in_image_mid_third": float(
                np.mean([(1 / 3) <= y < (2 / 3) for y in lower_as_mid])
            )
            if lower_as_mid
            else None,
            "lower_ok_in_image_low_third": float(np.mean([y >= 2 / 3 for y in lower_ok]))
            if lower_ok
            else None,
            "lower_as_middle_mid_mass": float(
                np.mean([r["mid_mass"] for r in lower if r["gen"] == "middle"])
            )
            if lower_as_mid
            else None,
            "lower_ok_low_mass": float(np.mean([r["low_mass"] for r in lower if r["gen"] == "lower"]))
            if lower_ok
            else None,
        }
    return out


def plot(rows, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2), sharey=True)
    bins = np.linspace(0, 1, 25)
    side_name = {"left": "左肺", "right": "右肺"}
    for col, side in enumerate(SIDES):
        sub = [r for r in rows if r["side"] == side]
        ax = axes[0, col]
        for key, color, label in (
            ("middle", "#e09f3e", "caption 中"),
            ("lower", "#d32f2f", "caption 下"),
        ):
            ys = np.array([r["y"] for r in sub if r["cap"] == key])
            ax.hist(ys, bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=color,
                    label="%s  均值 %.2f" % (label, ys.mean()))
            ax.hist(ys, bins=bins, density=True, histtype="step", color=color, lw=1.6)
        ax.axvline(1 / 3, color="gray", ls="--", lw=1)
        ax.axvline(2 / 3, color="gray", ls="--", lw=1)
        ax.set_xlim(0, 1)
        ax.set_title("%s  中心高度" % side_name[side], fontsize=12, color=NAVY)
        ax.legend(frameon=False, fontsize=8)
        ax.set_xlabel("图像高度  0顶 1底")

        ax = axes[1, col]
        groups = [
            ([r["y"] for r in sub if r["cap"] == "middle"], "#e09f3e", "caption 中"),
            ([r["y"] for r in sub if r["cap"] == "lower" and r["gen"] == "middle"], "#ff7043",
             "caption 下，生成成中"),
            ([r["y"] for r in sub if r["cap"] == "lower" and r["gen"] == "lower"], "#6a1b9a",
             "caption 下，生成仍是下"),
        ]
        for ys, color, label in groups:
            ys = np.asarray(ys, dtype=np.float64)
            if ys.size == 0:
                continue
            ax.hist(ys, bins=bins, density=True, histtype="stepfilled", alpha=0.30, color=color,
                    label="%s  n=%d  均值 %.2f" % (label, ys.size, ys.mean()))
            ax.hist(ys, bins=bins, density=True, histtype="step", color=color, lw=1.6)
        ax.axvline(1 / 3, color="gray", ls="--", lw=1)
        ax.axvline(2 / 3, color="gray", ls="--", lw=1)
        ax.set_xlim(0, 1)
        ax.set_title("%s  生成对错对应的高度" % side_name[side], fontsize=12, color=NAVY)
        ax.legend(frameon=False, fontsize=8)
        ax.set_xlabel("图像高度  0顶 1底")
    axes[0, 0].set_ylabel("密度")
    axes[1, 0].set_ylabel("密度")
    fig.suptitle("生成文本误判  vs  感染中心高度", fontsize=12, color=NAVY)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def main():
    setup_font()
    os.makedirs(OUT, exist_ok=True)
    rows = collect()
    stats = summarize(rows)
    plot(rows, os.path.join(OUT, "fig10_error_vs_height.png"))
    path = os.path.join(OUT, "error_vs_height.json")
    with open(path, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
