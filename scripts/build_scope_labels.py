#!/usr/bin/env python3
"""Rewrite original location captions into scope labels.

Per lung side:
  none      caption does not mention this side
  upper     only upper
  midlower  middle, lower, or middle+lower
  all       all, upper+middle, or upper+lower
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from plot_centroid_stats import caption_to_bits, named_zones

SIDES = ("left", "right")
PHRASE = {
    "upper": "upper {side} lung",
    "midlower": "middle lower {side} lung",
    "all": "all {side} lung",
}


def normalize_caption(cap):
    c = str(cap).lower()
    c = c.replace("leflung", "left lung")
    c = c.replace("lift", "left")
    c = c.replace("rught", "right")
    c = c.replace("iddle", "middle")
    c = c.replace("mddle", "middle")
    c = c.replace("higher", "upper")
    return c


def side_mentioned(cap, side):
    return side in normalize_caption(cap)


def side_scope(bits, side, cap):
    named = named_zones(bits, side)
    if not named:
        return "all" if side_mentioned(cap, side) else "none"
    if named == [0]:
        return "upper"
    if named == [0, 1, 2] or 0 in named:
        return "all"
    return "midlower"


def scope_caption(left, right):
    parts = []
    if left != "none":
        parts.append(PHRASE[left].format(side="left"))
    if right != "none":
        parts.append(PHRASE[right].format(side="right"))
    if not parts:
        return ""
    return " and ".join(parts) + "."


def convert(src, dst):
    df = pd.read_csv(src)
    rows = []
    counts = {"left": Counter(), "right": Counter()}
    pair = Counter()
    for _, row in df.iterrows():
        cap = normalize_caption(row.Description)
        bits = caption_to_bits(cap)
        left = side_scope(bits, "left", cap)
        right = side_scope(bits, "right", cap)
        counts["left"][left] += 1
        counts["right"][right] += 1
        pair[left + "|" + right] += 1
        rows.append(
            {
                "Image": row.Image,
                "Description": scope_caption(left, right),
                "left_label": left,
                "right_label": right,
                "orig_caption": row.Description,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(dst, index=False)
    return {
        "n": len(out),
        "uniq_caption": int(out.Description.nunique()),
        "left": dict(counts["left"]),
        "right": dict(counts["right"]),
        "pair_top": pair.most_common(8),
        "empty_caption": int((out.Description == "").sum()),
    }


def main():
    src_dir = os.path.join(ROOT, "data/prompt_gran")
    summary = {}
    for split, src_name, dst_name in (
        ("train", "train_location.csv", "train_location_scope.csv"),
        ("test", "test_location.csv", "test_location_scope.csv"),
    ):
        summary[split] = convert(
            os.path.join(src_dir, src_name),
            os.path.join(src_dir, dst_name),
        )
        print(split, summary[split], flush=True)
    path = os.path.join(ROOT, "experiments/scope_label_stats.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
