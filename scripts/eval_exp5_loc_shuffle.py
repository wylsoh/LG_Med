#!/usr/bin/env python3
"""Exp5 location-shuffle probe: does flipping laterality change the mask?

For each image:
  - pred_ok  = model(image, true location text)
  - pred_bad = model(image, laterality-corrupted text)
Report:
  - Dice(ok|GT), Dice(bad|GT), ΔDice
  - mask IoU(ok, bad)  — lower = more location-sensitive
  - bad empty rate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    NormalizeIntensityd,
    Resized,
    ToTensord,
)
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.wrapper import LanGuideMedSegWrapper  # noqa: E402
import utils.config as config  # noqa: E402


def soft_iou(a: torch.Tensor, b: torch.Tensor, eps=1e-6) -> float:
    a = a.float().view(-1)
    b = b.float().view(-1)
    inter = (a * b).sum()
    union = a.sum() + b.sum() - inter
    return float(((inter + eps) / (union + eps)).item())


def dice_np(pred, gt, eps=1e-6):
    p = pred.reshape(-1).astype(np.float64)
    g = gt.reshape(-1).astype(np.float64)
    inter = (p * g).sum()
    return float((2 * inter + eps) / (p.sum() + g.sum() + eps))


@torch.no_grad()
def predict(model, image, text, device):
    pred = model([image.unsqueeze(0).to(device), text])
    if isinstance(pred, (tuple, list)):
        pred = pred[0]
    return (pred[0, 0] > 0.5).float().cpu()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="./config/training_exp5_textfix_v4.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--csv", default="./data/qata_prompt_exp5/test.csv")
    ap.add_argument("--root", default=None)
    ap.add_argument("--subset", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cfg = config.load_cfg_from_cfg_file(args.config)
    root_path = args.root or cfg.test_root_path
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LanGuideMedSegWrapper(cfg)
    state = torch.load(args.ckpt, map_location="cpu")
    sd = state["state_dict"] if "state_dict" in state else state
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    tok = AutoTokenizer.from_pretrained(cfg.bert_type, trust_remote_code=True)
    max_len = int(getattr(cfg, "text_max_length", 24) or 24)
    import pandas as pd

    df = pd.read_csv(args.csv)
    rng = np.random.RandomState(args.seed)
    n = len(df) if args.subset <= 0 else min(args.subset, len(df))
    idxs = sorted(rng.choice(len(df), size=n, replace=False).tolist()) if args.subset > 0 else list(range(len(df)))

    img_tf = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Resized(keys=["image"], spatial_size=list(cfg.image_size)),
            Resized(keys=["label"], spatial_size=list(cfg.image_size), mode="nearest"),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            ToTensord(keys=["image", "label"]),
        ]
    )

    def enc(caption: str):
        out = tok.encode_plus(
            caption,
            padding="max_length",
            max_length=max_len,
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return {
            "input_ids": out["input_ids"].to(device),
            "attention_mask": out["attention_mask"].to(device),
        }

    dice_ok, dice_bad, iou_pair, bad_empty = [], [], [], 0
    for j, i in enumerate(idxs):
        row = df.iloc[i]
        name = str(row["Image"])
        img_name = name.replace("mask_", "", 1)
        data = img_tf(
            {
                "image": f"{root_path}/Images/{img_name}",
                "label": f"{root_path}/GTs/{name}",
            }
        )
        image = data["image"].float()
        if image.shape[0] == 1:
            image = image.repeat(3, 1, 1)
        gt = (data["label"].float() > 0.5).float()[0].numpy()

        cap_ok = str(row.get("prompt_location") or row["Description"])
        cap_bad = LanGuideMedSegWrapper._corrupt_location_caption(cap_ok)
        m_ok = predict(model, image, enc(cap_ok), device)
        m_bad = predict(model, image, enc(cap_bad), device)
        dice_ok.append(dice_np(m_ok.numpy(), gt))
        dice_bad.append(dice_np(m_bad.numpy(), gt))
        iou_pair.append(soft_iou(m_ok, m_bad))
        if float(m_bad.mean()) < 0.001:
            bad_empty += 1
        if (j + 1) % 100 == 0:
            print(f"[{j+1}/{n}] ΔDice={np.mean(dice_ok)-np.mean(dice_bad):.4f} IoU(ok,bad)={np.mean(iou_pair):.4f}", flush=True)

    payload = {
        "tag": args.tag or Path(args.ckpt).name,
        "ckpt": str(Path(args.ckpt).resolve()),
        "n": n,
        "dice_ok_mean": float(np.mean(dice_ok)),
        "dice_bad_mean": float(np.mean(dice_bad)),
        "delta_dice_ok_minus_bad": float(np.mean(dice_ok) - np.mean(dice_bad)),
        "mask_iou_ok_bad_mean": float(np.mean(iou_pair)),
        "bad_empty_rate": bad_empty / max(1, n),
        "readme": {
            "dice_ok": "Dice(true location text, GT) — higher better",
            "dice_bad": "Dice(corrupted location text, GT) — should DROP if model listens",
            "delta": "ok - bad — larger = more location control",
            "mask_iou_ok_bad": "IoU between ok/bad masks — LOWER = more spatial change when loc flips",
            "bad_empty_rate": "fraction of flipped-loc preds that are nearly empty",
        },
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))
    print(f"Wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
