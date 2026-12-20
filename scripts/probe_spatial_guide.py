#!/usr/bin/env python3
"""Zero-training probe: turn zone labels into spatial maps and gate existing preds.

This is a small test of spatial guidance, not a trained module.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

import utils.config as config
from engine.wrapper import LanGuideMedSegWrapper
from plot_centroid_stats import caption_to_bits, named_zones
from plot_lung_relative_stats import CACHE_DIR, load_cache
from utils.dataset import QaTa

TEST_GT = "/root/autodl-tmp/data/QaTa-COV19-v2/Test/GTs"
OUT = os.path.join(ROOT, "experiments/spatial_guide_probe.json")
SIDES = ("left", "right")
FLOOR = 0.35


def lung_thirds(lung):
    ys = np.where(lung)[0]
    if ys.size == 0:
        return [np.zeros_like(lung, dtype=bool) for _ in range(3)]
    top, bot = int(ys.min()), int(ys.max())
    span = max(bot - top + 1, 1)
    bands = []
    for zi in range(3):
        y0 = top + zi * span // 3
        y1 = top + (zi + 1) * span // 3 if zi < 2 else bot + 1
        region = lung.copy()
        region[:y0] = False
        region[y1:] = False
        bands.append(region)
    return bands


def dice_iou(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = float((pred & gt).sum())
    ps, gs = float(pred.sum()), float(gt.sum())
    dice = 1.0 if ps + gs == 0 else 2.0 * inter / (ps + gs)
    iou = 1.0 if ps + gs - inter == 0 else inter / (ps + gs - inter)
    return dice, iou, inter, ps, gs


def summarize(rows):
    dices = np.array([r[0] for r in rows], dtype=np.float64)
    ious = np.array([r[1] for r in rows], dtype=np.float64)
    inter = sum(r[2] for r in rows)
    ps = sum(r[3] for r in rows)
    gs = sum(r[4] for r in rows)
    micro = 1.0 if ps + gs == 0 else 2.0 * inter / (ps + gs)
    return {
        "micro_dice": float(micro),
        "mean_dice": float(dices.mean()),
        "mean_iou": float(ious.mean()),
        "n": len(rows),
    }


def zone_maps(bits, lungs):
    hard = np.zeros((224, 224), dtype=np.float32)
    lat = np.zeros((224, 224), dtype=np.float32)
    lung_union = np.zeros((224, 224), dtype=bool)
    for side in SIDES:
        lung = lungs[side]["lung"]
        lung_union |= lung
        named = named_zones(bits, side)
        if not named:
            continue
        lat[lung] = 1.0
        bands = lung_thirds(lung)
        for zi in named:
            hard[bands[zi]] = 1.0
    if hard.max() == 0:
        return hard, hard, lat
    soft = gaussian_filter(hard, sigma=(6.0, 2.0))
    mx = float(soft.max())
    if mx > 0:
        soft = soft / mx
    soft = np.clip(soft, 0.0, 1.0) * lung_union.astype(np.float32)
    return hard, soft.astype(np.float32), lat


def bound_map(gt, lungs):
    prior = np.zeros((224, 224), dtype=np.float32)
    for side in SIDES:
        lung = lungs[side]["lung"]
        inf = gt & lung
        if not inf.any():
            continue
        ys = np.where(inf)[0]
        y0, y1 = int(ys.min()), int(ys.max())
        band = lung.copy()
        band[:y0] = False
        band[y1 + 1 :] = False
        prior[band] = 1.0
    return prior


def gate(prob, prior, floor):
    if float(prior.max()) <= 0:
        return prob
    return prob * (floor + (1.0 - floor) * prior)


@torch.no_grad()
def infer(ckpt, csv_path, empty_text=False, batch_size=32):
    cfg = config.load_cfg_from_cfg_file("./config/training.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = QaTa(
        csv_path=csv_path,
        root_path=cfg.test_root_path,
        tokenizer=cfg.bert_type,
        image_size=cfg.image_size,
        mode="test",
        text_max_length=getattr(cfg, "text_max_length", 24),
    )
    if empty_text:
        ds.caption_list = [""] * len(ds.caption_list)
        for fam in ds.family_captions:
            ds.family_captions[fam] = [""] * len(ds.family_captions[fam])
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)
    model = LanGuideMedSegWrapper(cfg)
    blob = torch.load(ckpt, map_location="cpu")
    sd = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    probs = []
    for x, _y in dl:
        image, text = x
        image = image.to(device)
        if isinstance(text, dict):
            text = {k: v.to(device) for k, v in text.items()}
        pred = model([image, text])
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
        pred = pred.detach().float().cpu().numpy()
        for i in range(pred.shape[0]):
            probs.append(pred[i, 0].T.copy())
    return ds.image_list, probs


def load_gt(name):
    return np.array(Image.open(os.path.join(TEST_GT, name))) > 127


def eval_setting(names, probs, priors, floor):
    rows = []
    cover = []
    for name, prob, prior in zip(names, probs, priors):
        gt = load_gt(name)
        gated = gate(prob, prior, floor)
        pred = gated > 0.5
        rows.append(dice_iou(pred, gt))
        cover.append(dice_iou(prior > 0.5, gt)[:2] + (0, 0, 0))
    out = summarize(rows)
    out["prior_mean_dice"] = float(np.mean([c[0] for c in cover]))
    out["prior_mean_recall"] = float(
        np.mean(
            [
                0.0
                if load_gt(n).sum() == 0
                else float(((p > 0.5) & load_gt(n)).sum()) / float(load_gt(n).sum())
                for n, p in zip(names, priors)
            ]
        )
    )
    return out


def main():
    os.chdir(ROOT)
    loc_df = pd.read_csv("./data/prompt_gran/test_location.csv")
    lung3_df = pd.read_csv("./data/prompt_gran/test_location_lung3.csv")
    gen_df = pd.read_csv("./data/prompt_gran/test_location_lung3_from_notext.csv")
    names = list(loc_df.Image)
    assert names == list(lung3_df.Image) == list(gen_df.Image)

    print("building priors", flush=True)
    priors = {k: [] for k in ("orig_hard", "orig_soft", "orig_lat", "lung3_soft", "gen_soft", "gt_bound")}
    cover_only = {k: [] for k in priors}
    for i, name in enumerate(names):
        gt = load_gt(name)
        lungs = load_cache(CACHE_DIR, name)
        maps = {
            "orig": zone_maps(caption_to_bits(loc_df.Description.iloc[i]), lungs),
            "lung3": zone_maps(caption_to_bits(lung3_df.Description.iloc[i]), lungs),
            "gen": zone_maps(caption_to_bits(gen_df.Description.iloc[i]), lungs),
        }
        packed = {
            "orig_hard": maps["orig"][0],
            "orig_soft": maps["orig"][1],
            "orig_lat": maps["orig"][2],
            "lung3_soft": maps["lung3"][1],
            "gen_soft": maps["gen"][1],
            "gt_bound": bound_map(gt, lungs),
        }
        for k, prior in packed.items():
            priors[k].append(prior)
            cover_only[k].append(dice_iou(prior > 0.5, gt))
        if (i + 1) % 500 == 0:
            print("priors %d/%d" % (i + 1, len(names)), flush=True)

    results = {"n": len(names), "floor": FLOOR, "prior_coverage": {}, "runs": {}}
    for k, rows in cover_only.items():
        recs = []
        for name, prior in zip(names, priors[k]):
            gt = load_gt(name)
            recs.append(
                0.0 if gt.sum() == 0 else float(((prior > 0.5) & gt).sum()) / float(gt.sum())
            )
        results["prior_coverage"][k] = {
            "mean_dice": float(np.mean([r[0] for r in rows])),
            "mean_iou": float(np.mean([r[1] for r in rows])),
            "mean_recall": float(np.mean(recs)),
        }
        print("coverage", k, results["prior_coverage"][k], flush=True)

    jobs = [
        ("official_notext", "./save_model/official_notext.ckpt", "./data/prompt_gran/test_no_text.csv", True),
        ("official_loc", "./save_model/official_loc.ckpt", "./data/prompt_gran/test_location.csv", False),
        (
            "loc_lung3",
            "./outputs/runs/1219_2333_loc_lung3_bs32/checkpoints/epoch23_dice0.8809.ckpt",
            "./data/prompt_gran/test_location_lung3.csv",
            False,
        ),
    ]
    for tag, ckpt, csv_path, empty in jobs:
        print("infer", tag, flush=True)
        got_names, probs = infer(ckpt, csv_path, empty_text=empty)
        assert got_names == names
        base_rows = [dice_iou(p > 0.5, load_gt(n)) for n, p in zip(names, probs)]
        run = {"base": summarize(base_rows), "gated": {}}
        print(tag, "base", run["base"], flush=True)
        gate_keys = ["orig_soft", "orig_lat", "lung3_soft", "gen_soft", "gt_bound"]
        if tag == "official_loc":
            gate_keys = ["orig_soft", "orig_lat", "gt_bound"]
        if tag == "loc_lung3":
            gate_keys = ["lung3_soft", "gen_soft", "gt_bound"]
        for key in gate_keys:
            for floor, fname in ((0.0, "hard"), (FLOOR, "soft")):
                scored = eval_setting(names, probs, priors[key], floor)
                run["gated"]["%s_%s" % (key, fname)] = scored
                print(tag, key, fname, scored, flush=True)
        results["runs"][tag] = run

    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
