#!/usr/bin/env python3
"""Recompute infection centroid height in CXAS lung-relative coordinates.

QaTa captions use viewer left/right. CXAS uses anatomical left/right, so lungs
are assigned to image sides by centroid x.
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
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from plot_centroid_stats import (  # noqa: E402
    CSV_PATH,
    DATA_ROOT,
    NAVY,
    caption_to_bits,
    load_pair,
    named_zones,
    overlap_1d,
    setup_font,
    zone_pattern,
)

CACHE_DIR = os.path.join(ROOT, "outputs/cxas_lung_masks")
ZONE_KEYS = ("apical", "upper", "mid", "base")
# CXAS anatomical names for image-left / image-right lungs.
SIDE_LUNGS = {
    "left": "right lung",
    "right": "left lung",
}
SIDE_ZONES = {
    "left": (
        "right apical zone lung",
        "right upper zone lung",
        "right mid zone lung",
        "right lung base",
    ),
    "right": (
        "left apical zone lung",
        "left upper zone lung",
        "left mid zone lung",
        "left lung base",
    ),
}
EXAMPLE_FILES = [
    ("mask_covid_231.png", "上肺", "upper left lung."),
    ("mask_covid_1043.png", "中肺", "middle left lung."),
    ("mask_covid_1007.png", "下肺", "lower left lung."),
    ("mask_covid_100.png", "双侧", "all left and all right"),
]


def _mask_id(label_mapper, name: str) -> int:
    return int(np.array(label_mapper[name]).flatten()[0])


def extract_cache(cache_dir: str, image_names):
    os.makedirs(cache_dir, exist_ok=True)
    todo = [n for n in image_names if not os.path.isfile(os.path.join(cache_dir, n + ".npz"))]
    print("cache hit %d  todo %d" % (len(image_names) - len(todo), len(todo)), flush=True)
    if not todo:
        return

    import torch
    from cxas import CXAS
    from cxas.label_mapper import label_mapper

    model = CXAS(model_name="M2F_anatomy_v2", gpus="0")
    lung_ids = {side: _mask_id(label_mapper, SIDE_LUNGS[side]) for side in ("left", "right")}
    zone_ids = {
        side: [_mask_id(label_mapper, n) for n in SIDE_ZONES[side]] for side in ("left", "right")
    }

    img_dir = os.path.join(DATA_ROOT, "Images")
    for i, mask_name in enumerate(todo, 1):
        img_name = mask_name.replace("mask_", "")
        pred = model.process_file(os.path.join(img_dir, img_name))
        seg = np.asarray(pred["segmentation_preds"][0]).astype(bool)
        payload = {}
        for side in ("left", "right"):
            lung = seg[lung_ids[side]]
            # Guard against a swapped prediction: keep the mask on the expected image half.
            if lung.any():
                cx = float(np.where(lung)[1].mean())
                if (side == "left" and cx >= 112) or (side == "right" and cx < 112):
                    other = "right" if side == "left" else "left"
                    lung = seg[lung_ids[other]]
            payload["lung_" + side] = lung.astype(np.uint8)
            zones = np.stack([seg[j] for j in zone_ids[side]], axis=0).astype(np.uint8)
            payload["zones_" + side] = zones
        np.savez_compressed(os.path.join(cache_dir, mask_name + ".npz"), **payload)
        if i % 200 == 0 or i == len(todo):
            print("extracted %d/%d" % (i, len(todo)), flush=True)
        del pred, seg
        if i % 500 == 0:
            torch.cuda.empty_cache()


def load_cache(cache_dir: str, mask_name: str):
    z = np.load(os.path.join(cache_dir, mask_name + ".npz"))
    out = {}
    for side in ("left", "right"):
        out[side] = {
            "lung": z["lung_" + side].astype(bool),
            "zones": z["zones_" + side].astype(bool),
        }
    return out


def lung_rel_y(cy: float, lung: np.ndarray):
    ys = np.where(lung)[0]
    if ys.size == 0:
        return None
    top, bot = float(ys.min()), float(ys.max())
    if bot <= top:
        return None
    return (cy - top) / (bot - top)


def mass_in_thirds(inf: np.ndarray, lung: np.ndarray):
    ys = np.where(lung)[0]
    if ys.size == 0 or inf.sum() == 0:
        return None
    top, bot = int(ys.min()), int(ys.max())
    h = max(bot - top + 1, 1)
    cuts = [top, top + h // 3, top + 2 * h // 3, bot + 1]
    mass = inf.sum(1).astype(np.float64)
    tot = max(mass.sum(), 1.0)
    return [float(mass[cuts[i] : cuts[i + 1]].sum() / tot) for i in range(3)]


def collect(df: pd.DataFrame, cache_dir: str):
    recs = []
    cover = []
    fail = 0
    for _, row in df.iterrows():
        img, gt = load_pair(row.Image)
        lungs = load_cache(cache_dir, row.Image)
        bits = caption_to_bits(row.Description)
        union = lungs["left"]["lung"] | lungs["right"]["lung"]
        if gt.any() and union.any():
            cover.append(float((gt & union).sum() / gt.sum()))
        sides = {}
        for side in ("left", "right"):
            lung = lungs[side]["lung"]
            inf = gt & lung
            if (not lung.any()) or inf.sum() < 20:
                # fallback: infection on that image half, kept at full image size
                h, w = gt.shape
                half = np.zeros_like(gt)
                if side == "left":
                    half[:, : w // 2] = gt[:, : w // 2]
                else:
                    half[:, w // 2 :] = gt[:, w // 2 :]
                if half.sum() < 20:
                    sides[side] = None
                    continue
                inf = half
            ys, xs = np.where(inf)
            cy = float(ys.mean())
            rel = lung_rel_y(cy, lung) if lung.any() else None
            if rel is None:
                fail += 1
            zone_mass = None
            if inf.sum() > 0:
                zm = lungs[side]["zones"]
                tot = float(inf.sum())
                zone_mass = {ZONE_KEYS[k]: float((inf & zm[k]).sum() / tot) for k in range(4)}
            sides[side] = {
                "cx": float(xs.mean()),
                "cy": cy,
                "area": int(inf.sum()),
                "rel_y": rel,
                "img_y": cy / gt.shape[0],
                "thirds": mass_in_thirds(inf, lung) if lung.any() else None,
                "zone_mass": zone_mass,
            }
        recs.append(
            {
                "image": row.Image,
                "caption": str(row.Description),
                "bits": bits,
                "img": img,
                "gt": gt,
                "lungs": lungs,
                "sides": sides,
            }
        )
    return recs, cover, fail


def summarize(recs, cover, fail):
    img_y = {k: [] for k in ["upper", "middle", "lower", "all", "multi"]}
    rel_y = {k: [] for k in ["upper", "middle", "lower", "all", "multi"]}
    lower_img_mid = []
    lower_lung_mid = []
    lower_lung_low = []
    zone_mass = {k: {z: [] for z in ZONE_KEYS} for k in ["upper", "middle", "lower"]}
    n_side = 0
    for r in recs:
        h = r["gt"].shape[0]
        for side in ("left", "right"):
            s = r["sides"][side]
            if s is None:
                continue
            key = zone_pattern(named_zones(r["bits"], side))
            n_side += 1
            img_y[key].append(s["img_y"])
            if s["rel_y"] is not None:
                rel_y[key].append(s["rel_y"])
            if key == "lower":
                # image thirds on this side's infection rows
                inf_rows = None
                gt = r["gt"]
                w = gt.shape[1]
                half = gt[:, : w // 2] if side == "left" else gt[:, w // 2 :]
                mass = half.sum(1).astype(np.float64)
                tot = max(mass.sum(), 1.0)
                lower_img_mid.append(float(mass[h // 3 : 2 * h // 3].sum() / tot))
                if s["thirds"] is not None:
                    lower_lung_mid.append(s["thirds"][1])
                    lower_lung_low.append(s["thirds"][2])
            if key in zone_mass and s["zone_mass"] is not None:
                for z in ZONE_KEYS:
                    zone_mass[key][z].append(s["zone_mass"][z])

    def ystat(arr):
        a = np.asarray(arr, dtype=np.float64)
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
        "n": len(recs),
        "n_side": n_side,
        "lung_fail_sides": fail,
        "gt_in_lung_mean": float(np.mean(cover)) if cover else None,
        "gt_in_lung_p10": float(np.percentile(cover, 10)) if cover else None,
        "img_y": {k: ystat(img_y[k]) for k in img_y},
        "rel_y": {k: ystat(rel_y[k]) for k in rel_y},
        "overlap_img_middle_lower": overlap_1d(img_y["middle"], img_y["lower"]),
        "overlap_rel_middle_lower": overlap_1d(rel_y["middle"], rel_y["lower"]),
        "overlap_img_upper_middle": overlap_1d(img_y["upper"], img_y["middle"]),
        "overlap_rel_upper_middle": overlap_1d(rel_y["upper"], rel_y["middle"]),
        "overlap_img_upper_lower": overlap_1d(img_y["upper"], img_y["lower"]),
        "overlap_rel_upper_lower": overlap_1d(rel_y["upper"], rel_y["lower"]),
        "lower_mass_image_middle_third": float(np.mean(lower_img_mid)) if lower_img_mid else None,
        "lower_mass_lung_middle_third": float(np.mean(lower_lung_mid)) if lower_lung_mid else None,
        "lower_mass_lung_lower_third": float(np.mean(lower_lung_low)) if lower_lung_low else None,
        "zone_mass": {
            k: {z: float(np.mean(zone_mass[k][z])) if zone_mass[k][z] else None for z in ZONE_KEYS}
            for k in zone_mass
        },
        "zone_mass_n": {k: len(zone_mass[k]["mid"]) for k in zone_mass},
    }
    return stats, img_y, rel_y


def plot_examples(recs_by_name, out_path: str):
    fig, axes = plt.subplots(2, 4, figsize=(12.0, 6.2))
    for i, (fn, title, cap) in enumerate(EXAMPLE_FILES):
        r = recs_by_name[fn]
        img, gt = r["img"], r["gt"]
        axes[0, i].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[0, i].set_title(title, fontsize=13, color=NAVY)
        axes[0, i].axis("off")
        overlay = np.dstack([img, img, img]).astype(np.float32)
        overlay[r["lungs"]["left"]["lung"]] = overlay[r["lungs"]["left"]["lung"]] * 0.70 + np.array(
            [0, 180, 200]
        ) * 0.30
        overlay[r["lungs"]["right"]["lung"]] = overlay[r["lungs"]["right"]["lung"]] * 0.70 + np.array(
            [220, 170, 0]
        ) * 0.30
        overlay[gt] = overlay[gt] * 0.40 + np.array([220, 40, 40]) * 0.60
        axes[1, i].imshow(overlay.astype(np.uint8))
        for side, col in (("left", "#00e5ff"), ("right", "#ffe082")):
            s = r["sides"][side]
            if s is None:
                continue
            axes[1, i].scatter(
                [s["cx"]], [s["cy"]], s=42, c=col, edgecolors="black", linewidths=0.6, zorder=3
            )
        axes[1, i].set_title(cap, fontsize=10)
        axes[1, i].axis("off")
    fig.suptitle("青=图像左侧肺    黄=图像右侧肺    红=感染    点=该侧感染中心", fontsize=12, color=NAVY)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_yhist(img_y, rel_y, out_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), sharey=True)
    bins = np.linspace(0, 1, 25)
    colors = {"upper": "#1f77b4", "middle": "#e09f3e", "lower": "#d32f2f"}
    panels = [
        (axes[0], img_y, "图像坐标    0=图像顶    1=图像底", "图像高度"),
        (axes[1], rel_y, "肺内相对高度    0=肺尖    1=肺底", "肺内相对高度"),
    ]
    for ax, data, xlabel, title in panels:
        for key in ["upper", "middle", "lower"]:
            ys = np.asarray(data[key], dtype=np.float64)
            ax.hist(
                ys,
                bins=bins,
                density=True,
                histtype="stepfilled",
                alpha=0.35,
                color=colors[key],
                label="%s  均值 %.2f" % (key, ys.mean()),
            )
            ax.hist(ys, bins=bins, density=True, histtype="step", color=colors[key], lw=1.6)
        ax.axvline(1 / 3, color="gray", ls="--", lw=1)
        ax.axvline(2 / 3, color="gray", ls="--", lw=1)
        ax.set_xlim(0, 1)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=12, color=NAVY)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("密度")
    fig.suptitle("middle 与 lower：图像高度 vs 肺内相对高度", fontsize=12, color=NAVY)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=os.path.join(ROOT, "experiments/centroid_viz"))
    parser.add_argument("--cache_dir", default=CACHE_DIR)
    parser.add_argument("--skip_extract", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    setup_font()

    df = pd.read_csv(CSV_PATH)
    if not args.skip_extract:
        extract_cache(args.cache_dir, df["Image"].tolist())

    recs, cover, fail = collect(df, args.cache_dir)
    stats, img_y, rel_y = summarize(recs, cover, fail)
    by_name = {r["image"]: r for r in recs}
    plot_examples(by_name, os.path.join(args.out_dir, "fig5_lung_examples.png"))
    plot_yhist(img_y, rel_y, os.path.join(args.out_dir, "fig6_lung_rel_y_hist.png"))

    json_path = os.path.join(args.out_dir, "lung_relative_stats.json")
    with open(json_path, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("wrote", args.out_dir)


if __name__ == "__main__":
    main()
