"""Tolerance curve: how accurate must a text-free location predictor be?

Take the TRUE caption location clause and corrupt exactly k of its 6 zone bits
(k = 0..6), keeping the full-caption format. Measures how fast Dice collapses as
the predicted location becomes less accurate.

This bounds any image-derived pseudo-text method: if Dice is already below the
no-text baseline at k=1, the method needs near-perfect (>=5/6) location accuracy.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

import utils.config as config
from engine.wrapper import LanGuideMedSegWrapper
from utils.dataset import QaTa

ZONES = ["upper", "middle", "lower"]
SIDES = ["left", "right"]
PREFIX = "Bilateral pulmonary infection, two infected areas,"


def caption_to_bits(cap: str) -> np.ndarray:
    c = cap.lower()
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


def bits_to_caption(bits: np.ndarray) -> str:
    parts = []
    for side in SIDES:
        levels = [ZONES[zi] for zi in range(3) if bits[zi * 2 + SIDES.index(side)] > 0]
        if not levels:
            continue
        if len(levels) == 3:
            parts.append(f"all {side} lung")
        else:
            parts.append(" and ".join(f"{lv} {side} lung" for lv in levels))
    if not parts:
        return "no infected area."
    return " and ".join(parts) + "."


@torch.no_grad()
def evaluate(model, dl, device, tok, caps):
    tp = fp = fn = 0.0
    per_img = []
    pos = 0
    for x, y in dl:
        image, text = x
        bs = image.size(0)
        image = image.to(device)
        y = y.to(device)
        enc = tok(caps[pos: pos + bs], padding="max_length", truncation=True,
                  max_length=24, return_tensors="pt")
        pos += bs
        t2 = {k: v.to(device) for k, v in enc.items()}
        preds = model([image, t2])
        if isinstance(preds, (tuple, list)):
            preds = preds[0]
        pb = (preds > 0.5).float()
        yb = (y > 0.5).float()
        t = (pb * yb).sum(dim=(1, 2, 3))
        p = (pb * (1 - yb)).sum(dim=(1, 2, 3))
        f = ((1 - pb) * yb).sum(dim=(1, 2, 3))
        tp += t.sum().item(); fp += p.sum().item(); fn += f.sum().item()
        per_img.extend(((2 * t + 1e-6) / (2 * t + p + f + 1e-6)).cpu().tolist())
    return {
        "micro_dice": round(2 * tp / max(2 * tp + fp + fn, 1e-6), 5),
        "mean_dice": round(float(np.mean(per_img)), 5),
    }


def main():
    cfg = config.load_cfg_from_cfg_file("./config/training.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LanGuideMedSegWrapper(cfg)
    sd = torch.load("./save_model/official_full.ckpt", map_location="cpu")["state_dict"]
    model.load_state_dict(sd, strict=False)
    model = model.to(device).eval()

    tok = AutoTokenizer.from_pretrained(cfg.bert_type, trust_remote_code=True)

    df = pd.read_csv(cfg.train_csv_path)
    caps = list(df["Description"].fillna("").astype(str))
    valid_caps = caps[int(0.8 * len(caps)):]

    ds = QaTa(csv_path=cfg.train_csv_path, root_path=cfg.train_root_path,
              tokenizer=cfg.bert_type, image_size=cfg.image_size, mode="valid")
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4)

    true_bits = np.stack([caption_to_bits(c) for c in valid_caps])
    print(f"[info] n={len(valid_caps)} mean bits/img={true_bits.sum(1).mean():.2f}",
          flush=True)
    print(f"[info] all-zero captions={int((true_bits.sum(1)==0).sum())}", flush=True)

    results = {}
    rng = random.Random(42)

    # k = number of flipped bits
    for k in range(0, 7):
        caps_k = []
        for i in range(len(valid_caps)):
            b = true_bits[i].copy()
            if k > 0:
                flip = rng.sample(range(6), k)
                for j in flip:
                    b[j] = 1.0 - b[j]
            caps_k.append(f"{PREFIX} {bits_to_caption(b)}")
        r = evaluate(model, dl, device, tok, caps_k)
        results[f"k{k}"] = r
        print(f"  k={k} flipped bits: micro={r['micro_dice']:.5f} "
              f"mean={r['mean_dice']:.5f}", flush=True)

    out = Path("./experiments/textfree_tolerance.json")
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    print("\n" + "=" * 62)
    print("LOCATION-BIT TOLERANCE CURVE (valid, official_full)")
    print("=" * 62)
    k0 = results["k0"]["micro_dice"]
    for k in range(7):
        v = results[f"k{k}"]
        acc = (6 - k) / 6
        print(f"k={k} (bit acc {acc:.2f}): micro={v['micro_dice']:.5f} "
              f"Δ={100*(v['micro_dice']-k0):+.2f}pp")
    print("=" * 62)
    print("Reference: no_text = 0.77591")
    print("=" * 62)


if __name__ == "__main__":
    main()
