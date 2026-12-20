#!/usr/bin/env python3
"""Generated text with the lung3_scope rule: official_notext pred -> scope caption.

Train laterals keep the original caption, same as build_lung3_scope_labels.py.
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

import utils.config as config
from build_lung3_scope_labels import (
    LATERAL,
    bits_to_sgseg,
    bits_to_side_label,
    caption_to_bits,
    scope_caption,
    side_cover,
    side_label,
)
from engine.wrapper import LanGuideMedSegWrapper
from plot_lung_relative_stats import CACHE_DIR, load_cache
from plot_zone_error_stats import mask_to_bits_lung
from utils.dataset import QaTa

SPLITS = {
    "train": ("train_root_path", "train_no_text.csv", "train_location.csv"),
    "test": ("test_root_path", "test_no_text.csv", "test_location.csv"),
}


@torch.no_grad()
def build(split, model, cfg, device):
    root_key, notext_csv, loc_csv = SPLITS[split]
    ds = QaTa(
        csv_path="./data/prompt_gran/" + notext_csv,
        root_path=getattr(cfg, root_key),
        tokenizer=cfg.bert_type,
        image_size=cfg.image_size,
        mode="test",
    )
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
    orig = pd.read_csv("./data/prompt_gran/" + loc_csv)
    names = list(orig.Image)
    assert list(ds.image_list) == names
    rows, idx = [], 0
    for x, _y in dl:
        image, text = x
        image = image.to(device)
        if isinstance(text, dict):
            text = {k: v.to(device) for k, v in text.items()}
        pred = model([image, text])
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
        pred = (pred > 0.5).cpu().numpy()
        for i in range(pred.shape[0]):
            name = names[idx]
            if name in LATERAL:
                cap = orig.Description.iloc[idx]
                bits = caption_to_bits(cap)
                left, right = bits_to_side_label(bits, "left"), bits_to_side_label(bits, "right")
            else:
                m = pred[i, 0].astype(bool).T
                lungs = load_cache(CACHE_DIR, name)
                bits = mask_to_bits_lung(m, lungs)
                left = side_label(bits, "left", side_cover(m, lungs["left"]["lung"]))
                right = side_label(bits, "right", side_cover(m, lungs["right"]["lung"]))
                cap = scope_caption(left, right)
            rows.append(
                {
                    "Image": name,
                    "Description": cap,
                    "pseudo_label": json.dumps(bits_to_sgseg(bits)),
                    "left_label": left,
                    "right_label": right,
                }
            )
            idx += 1
    out = pd.DataFrame(rows)
    dst = "./data/prompt_gran/%s_location_lung3_scope_from_notext.csv" % split
    out.to_csv(dst, index=False)
    gt = pd.read_csv("./data/prompt_gran/%s_location_lung3_scope.csv" % split)
    acc = float((out.Description.values == gt.Description.values).mean())
    print(split, "wrote", dst, "n", len(out), "caption_exact_vs_gt", round(acc, 4), flush=True)


def main():
    os.chdir(ROOT)
    cfg = config.load_cfg_from_cfg_file("./config/training.yaml")
    device = torch.device("cuda")
    model = LanGuideMedSegWrapper(cfg)
    blob = torch.load("./save_model/official_notext.ckpt", map_location="cpu")
    model.load_state_dict(blob["state_dict"], strict=True)
    model = model.to(device).eval()
    for split in ("test", "train"):
        build(split, model, cfg, device)


if __name__ == "__main__":
    main()
