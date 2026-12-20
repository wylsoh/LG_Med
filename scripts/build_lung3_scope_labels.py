#!/usr/bin/env python3
"""Rewrite location labels from lung-relative thirds, then correct the wording.

Spatial rule, same as the lung3 rewrite:
  lung-relative thirds 0-1/3, 1/3-2/3, 2/3-1
  a third is on if infection covers more than 1% of that third

Wording correction:
  exclusive upper / middle / lower stay as written
  middle+lower -> middle lower
  write all only when infection covers at least half of that lung
  otherwise keep the lit thirds: upper middle / upper lower / upper middle lower
  no third lit -> omit that side

Laterals keep the original caption. Left/right lung thirds do not apply
the same way on a side view.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from plot_lung_relative_stats import CACHE_DIR, load_cache
from plot_zone_error_stats import mask_to_bits_lung

SIDES = ("left", "right")
ALL_COVER = 0.5
PHRASE = {
    "upper": "upper {side} lung",
    "middle": "middle {side} lung",
    "lower": "lower {side} lung",
    "midlower": "middle lower {side} lung",
    "upper_middle": "upper middle {side} lung",
    "upper_lower": "upper lower {side} lung",
    "upper_midlower": "upper middle lower {side} lung",
    "all": "all {side} lung",
}
DATA = {
    "train": (
        os.path.join(ROOT, "data/prompt_gran/train_location.csv"),
        "/root/autodl-tmp/data/QaTa-COV19-v2/Train/GTs",
        os.path.join(ROOT, "data/prompt_gran/train_location_lung3_scope.csv"),
    ),
    "test": (
        os.path.join(ROOT, "data/prompt_gran/test_location.csv"),
        "/root/autodl-tmp/data/QaTa-COV19-v2/Test/GTs",
        os.path.join(ROOT, "data/prompt_gran/test_location_lung3_scope.csv"),
    ),
}
# Visually confirmed laterals. Filename vp-ll is not a lateral flag.
LATERAL = {
    "mask_covid_22.png",
    "mask_covid_109.png",
    "mask_covid_155.png",
    "mask_covid_323.png",
    "mask_covid_391.png",
    "mask_covid_659.png",
    "mask_covid_891.png",
    "mask_covid_898.png",
    "mask_covid_899.png",
    "mask_covid_912.png",
    "mask_covid_923.png",
    "mask_covid_1109.png",
    "mask_covid_1176.png",
    "mask_covid_1383.png",
    "mask_covid_1517.png",
    "mask_covid_1642.png",
    "mask_covid_1690.png",
    "mask_covid_1706.png",
    "mask_covid_1770.png",
    "mask_covid_1797.png",
    "mask_covid_2047.png",
    "mask_covid_2084.png",
    "mask_covid_2155.png",
    "mask_covid_2353.png",
    "mask_covid_2693.png",
    "mask_covid_2739.png",
    "mask_covid_2783.png",
    "mask_covid_2848.png",
    "mask_covid_3023.png",
    "mask_covid_3197.png",
    "mask_covid_3225.png",
    "mask_covid_3227.png",
    "mask_covid_3443.png",
    "mask_covid_3446.png",
    "mask_covid_3550.png",
    "mask_covid_3570.png",
    "mask_covid_3833.png",
    "mask_covid_3993.png",
    "mask_covid_4010.png",
    "mask_covid_4559.png",
    "mask_sub-S10882_ses-E21824_run-1_bp-chest_vp-ap_cr.png",
}


def bits_to_sgseg(bits):
    return [
        int(bits[0]),
        int(bits[2]),
        int(bits[4]),
        int(bits[1]),
        int(bits[3]),
        int(bits[5]),
    ]


def side_cover(gt, lung):
    area = float(lung.sum())
    if area <= 0:
        return 0.0
    return float((gt & lung).sum()) / area


def side_label(bits, side, cover):
    si = 0 if side == "left" else 1
    named = tuple(zi for zi in range(3) if bits[zi * 2 + si] > 0)
    if not named:
        return "none"
    if named == (0,):
        return "upper"
    if named == (1,):
        return "middle"
    if named == (2,):
        return "lower"
    if named == (1, 2):
        return "midlower"
    if cover >= ALL_COVER:
        return "all"
    if named == (0, 1):
        return "upper_middle"
    if named == (0, 2):
        return "upper_lower"
    return "upper_midlower"


def caption_to_bits(cap):
    c = cap.lower()
    bits = np.zeros(6, dtype=np.float32)
    zones = ("upper", "middle", "lower")
    for side in SIDES:
        for seg in re.split(r"and|,", c):
            if side not in seg:
                continue
            levels = [z for z in zones if z in seg]
            if "all" in seg:
                levels = list(zones)
            for lv in levels:
                bits[zones.index(lv) * 2 + SIDES.index(side)] = 1.0
    return bits


def bits_to_side_label(bits, side):
    si = 0 if side == "left" else 1
    named = tuple(zi for zi in range(3) if bits[zi * 2 + si] > 0)
    if not named:
        return "none"
    if named == (0,):
        return "upper"
    if named == (1,):
        return "middle"
    if named == (2,):
        return "lower"
    if named == (1, 2):
        return "midlower"
    if named == (0, 1):
        return "upper_middle"
    if named == (0, 2):
        return "upper_lower"
    if named == (0, 1, 2):
        return "all"
    return "upper_midlower"


def scope_caption(left, right):
    parts = []
    if left != "none":
        parts.append(PHRASE[left].format(side="left"))
    if right != "none":
        parts.append(PHRASE[right].format(side="right"))
    if not parts:
        return "no infected area."
    return " and ".join(parts) + "."


def load_gt(gt_root, mask_name):
    return np.array(Image.open(os.path.join(gt_root, mask_name))) > 127


def convert(split):
    src, gt_root, dst = DATA[split]
    df = pd.read_csv(src)
    rows = []
    counts = {"left": Counter(), "right": Counter()}
    pair = Counter()
    raw_pat = Counter()
    n_lateral = 0
    for _, row in df.iterrows():
        if row.Image in LATERAL:
            bits = caption_to_bits(row.Description)
            left = bits_to_side_label(bits, "left")
            right = bits_to_side_label(bits, "right")
            caption = row.Description
            n_lateral += 1
        else:
            gt = load_gt(gt_root, row.Image)
            lungs = load_cache(CACHE_DIR, row.Image)
            bits = mask_to_bits_lung(gt, lungs)
            left = side_label(bits, "left", side_cover(gt, lungs["left"]["lung"]))
            right = side_label(bits, "right", side_cover(gt, lungs["right"]["lung"]))
            caption = scope_caption(left, right)
        counts["left"][left] += 1
        counts["right"][right] += 1
        pair[left + "|" + right] += 1
        raw_pat[
            "".join(str(int(bits[zi * 2])) for zi in range(3))
            + "|"
            + "".join(str(int(bits[zi * 2 + 1])) for zi in range(3))
        ] += 1
        rows.append(
            {
                "Image": row.Image,
                "Description": caption,
                "pseudo_label": json.dumps(bits_to_sgseg(bits)),
                "left_label": left,
                "right_label": right,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(dst, index=False)
    return {
        "n": len(out),
        "n_lateral_kept": n_lateral,
        "uniq_caption": int(out.Description.nunique()),
        "empty_or_none": int((out.Description == "no infected area.").sum()),
        "left": dict(counts["left"]),
        "right": dict(counts["right"]),
        "pair_top": pair.most_common(10),
        "caption_top": out.Description.value_counts().head(10).to_dict(),
        "dst": dst,
    }


def main():
    summary = {}
    for split in ("train", "test"):
        summary[split] = convert(split)
        print(split, json.dumps(summary[split], ensure_ascii=False), flush=True)
    path = os.path.join(ROOT, "experiments/lung3_scope_label_stats.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
