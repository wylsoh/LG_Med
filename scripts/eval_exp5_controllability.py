#!/usr/bin/env python3
"""Exp5: opacity/pneumonia text stress + controllability metrics.

For each test image (or subset):
  prompts = location / pneumonia / fluffy opacity / airspace opacity / reason / neg*
  - Dice vs GT per prompt
  - pairwise mask IoU (does the mask change with text?)
  - pneumonia vs opacity systematic bias
  - negative-prompt empty-mask rate

Saves JSON + failure-case figures under experiments/figures/exp5/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    NormalizeIntensityd,
    Resized,
    ToTensord,
)
from torch.utils.data import DataLoader
from torchmetrics import Dice
from torchmetrics.classification import BinaryJaccardIndex
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.wrapper import LanGuideMedSegWrapper  # noqa: E402
from utils.dataset import DEFAULT_NEG_PROMPTS, FAMILY_COLUMNS  # noqa: E402
import utils.config as config  # noqa: E402

PROMPT_KEYS = (
    "location",
    "disease",  # pneumonia
    "opacity",  # fluffy
    "airspace",
    "reason",
)


def soft_iou(a: torch.Tensor, b: torch.Tensor, eps=1e-6) -> float:
    """Binary mask IoU; a,b in {0,1}, shape [1,H,W] or [H,W]."""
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


class MultiPromptQaTa(torch.utils.data.Dataset):
    """One sample → image + dict of tokenized prompts + gt."""

    def __init__(self, csv_path, root_path, tokenizer, image_size=(224, 224), max_len=24):
        self.df = pd.read_csv(csv_path)
        self.root_path = root_path
        self.image_size = list(image_size)
        self.max_len = int(max_len)
        self.tok = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True)
        self.img_tf = Compose(
            [
                LoadImaged(keys=["image", "label"]),
                EnsureChannelFirstd(keys=["image", "label"]),
                Resized(keys=["image"], spatial_size=self.image_size),
                Resized(keys=["label"], spatial_size=self.image_size, mode="nearest"),
                NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
                ToTensord(keys=["image", "label"]),
            ]
        )
        # ensure airspace
        if "prompt_airspace" not in self.df.columns:
            locs = self.df.get("location_span", self.df["Description"])
            self.df["prompt_airspace"] = [
                f"Airspace opacity in {str(x).rstrip('.')}." for x in locs
            ]

    def __len__(self):
        return len(self.df)

    def _enc(self, caption: str):
        out = self.tok.encode_plus(
            caption,
            padding="max_length",
            max_length=self.max_len,
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return out["input_ids"].squeeze(0), out["attention_mask"].squeeze(0)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        name = str(row["Image"])  # GT filename often starts with mask_
        img_name = name.replace("mask_", "", 1)
        img_path = f"{self.root_path}/Images/{img_name}"
        mask_path = f"{self.root_path}/GTs/{name}"
        data = self.img_tf({"image": img_path, "label": mask_path})
        image = data["image"].float()
        gt = (data["label"].float() > 0.5).float()
        if image.shape[0] == 1:
            image = image.repeat(3, 1, 1)

        prompts = {
            "location": str(row.get("prompt_location") or row["Description"]),
            "disease": str(row["prompt_disease"]),
            "opacity": str(row["prompt_opacity"]),
            "airspace": str(row["prompt_airspace"]),
            "reason": str(row["prompt_reason"]),
            "neg0": DEFAULT_NEG_PROMPTS[0],
            "neg1": DEFAULT_NEG_PROMPTS[2],  # pneumothorax
        }
        texts = {}
        for k, cap in prompts.items():
            ids, mask = self._enc(cap)
            texts[k] = {"input_ids": ids, "attention_mask": mask, "caption": cap}
        return image, gt, texts, name


@torch.no_grad()
def predict(model, image, text_dict, device):
    text = {
        "input_ids": text_dict["input_ids"].unsqueeze(0).to(device),
        "attention_mask": text_dict["attention_mask"].unsqueeze(0).to(device),
    }
    pred = model([image.unsqueeze(0).to(device), text])
    if isinstance(pred, (tuple, list)):
        pred = pred[0]
    return (pred[0, 0] > 0.5).float().cpu()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="./config/training_exp1a_loc.yaml")
    ap.add_argument(
        "--ckpt",
        default="./save_model/exp1a_loc_best.ckpt",
    )
    ap.add_argument("--csv", default="./data/qata_prompt_exp5/test.csv")
    ap.add_argument("--root", default=None, help="override test_root_path")
    ap.add_argument("--subset", type=int, default=400, help="0 = full test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_json", default="./experiments/exp5_results/controllability.json")
    ap.add_argument("--fig_dir", default="./experiments/figures/exp5")
    ap.add_argument("--ignore_iou_thresh", type=float, default=0.92)
    args = ap.parse_args()

    cfg = config.load_cfg_from_cfg_file(args.config)
    # point DATA at exp5 csv if present
    root_path = args.root or cfg.test_root_path
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LanGuideMedSegWrapper(cfg)
    state = torch.load(args.ckpt, map_location="cpu")
    sd = state["state_dict"] if "state_dict" in state else state
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()

    ds = MultiPromptQaTa(
        args.csv,
        root_path,
        cfg.bert_type,
        image_size=cfg.image_size,
        max_len=int(getattr(cfg, "text_max_length", 24) or 24),
    )
    n = len(ds) if not args.subset else min(args.subset, len(ds))
    rng = np.random.RandomState(args.seed)
    idxs = list(range(len(ds))) if n == len(ds) else sorted(rng.choice(len(ds), n, replace=False).tolist())

    # accumulators
    dice_sums = {k: [] for k in list(PROMPT_KEYS) + ["neg0", "neg1"]}
    pair_ious = {}  # (a,b) -> list
    pneu_opac_iou = []
    pneu_air_iou = []
    fluffy_air_iou = []
    failures = []  # high agreement across prompts
    neg_empty = {"neg0": 0, "neg1": 0}
    neg_n = 0

    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    for j, idx in enumerate(idxs):
        image, gt, texts, name = ds[idx]
        masks = {}
        for k, td in texts.items():
            m = predict(model, image, td, device)
            masks[k] = m
            d = dice_np(m.numpy(), gt[0].numpy())
            dice_sums[k].append(d)
            if k.startswith("neg"):
                if float(m.mean()) < 0.001:
                    neg_empty[k] += 1
        neg_n += 1

        # pairwise among positive prompts
        pos = list(PROMPT_KEYS)
        for a_i, a in enumerate(pos):
            for b in pos[a_i + 1 :]:
                pair_ious.setdefault(f"{a}|{b}", []).append(soft_iou(masks[a], masks[b]))

        po = soft_iou(masks["disease"], masks["opacity"])
        pa = soft_iou(masks["disease"], masks["airspace"])
        fa = soft_iou(masks["opacity"], masks["airspace"])
        pneu_opac_iou.append(po)
        pneu_air_iou.append(pa)
        fluffy_air_iou.append(fa)

        # "ignores text" if disease≈opacity≈airspace≈location
        mean_agree = np.mean(
            [
                soft_iou(masks["location"], masks["disease"]),
                soft_iou(masks["location"], masks["opacity"]),
                soft_iou(masks["disease"], masks["opacity"]),
                soft_iou(masks["disease"], masks["airspace"]),
                soft_iou(masks["opacity"], masks["airspace"]),
            ]
        )
        if mean_agree >= args.ignore_iou_thresh:
            failures.append(
                {
                    "image": name,
                    "idx": int(idx),
                    "mean_prompt_iou": float(mean_agree),
                    "dice_location": float(dice_sums["location"][-1]),
                    "dice_disease": float(dice_sums["disease"][-1]),
                    "dice_opacity": float(dice_sums["opacity"][-1]),
                }
            )

        if (j + 1) % 50 == 0:
            print(f"[{j+1}/{n}] failures_so_far={len(failures)}", flush=True)

    # save top failure figures
    failures = sorted(failures, key=lambda x: -x["mean_prompt_iou"])
    for fi, fail in enumerate(failures[:12]):
        image, gt, texts, name = ds[fail["idx"]]
        masks = {k: predict(model, image, texts[k], device) for k in PROMPT_KEYS}
        # show image as first channel mean
        img_np = image.mean(0).numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-6)
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.ravel()
        axes[0].imshow(img_np, cmap="gray")
        axes[0].set_title("CXR")
        axes[1].imshow(gt[0].numpy(), cmap="gray")
        axes[1].set_title("GT")
        for ax, k in zip(axes[2:], PROMPT_KEYS):
            ax.imshow(masks[k].numpy(), cmap="gray")
            ax.set_title(k)
        for ax in axes:
            ax.axis("off")
        fig.suptitle(
            f"{name} mean_prompt_IoU={fail['mean_prompt_iou']:.3f}", fontsize=10
        )
        fig.tight_layout()
        fig.savefig(fig_dir / f"fail_{fi:02d}_{Path(name).stem}.png", dpi=120)
        plt.close(fig)

    def mean_std(xs):
        if not xs:
            return None, None
        return float(np.mean(xs)), float(np.std(xs))

    dice_summary = {k: {"mean": mean_std(v)[0], "std": mean_std(v)[1], "n": len(v)} for k, v in dice_sums.items()}
    pair_summary = {k: {"mean": mean_std(v)[0], "std": mean_std(v)[1]} for k, v in pair_ious.items()}

    # bias: pneumonia Dice − fluffy Dice (systematic)
    bias_pneu_fluffy = float(
        np.mean(np.array(dice_sums["disease"]) - np.array(dice_sums["opacity"]))
    )
    bias_pneu_air = float(
        np.mean(np.array(dice_sums["disease"]) - np.array(dice_sums["airspace"]))
    )

    cross_prompt_iou_mean = float(
        np.mean([pair_summary[k]["mean"] for k in pair_summary if pair_summary[k]["mean"] is not None])
    )
    text_ignored = cross_prompt_iou_mean >= args.ignore_iou_thresh

    payload = {
        "ckpt": str(Path(args.ckpt).resolve()),
        "config": args.config,
        "n_images": n,
        "dice_by_prompt": dice_summary,
        "pairwise_mask_iou": pair_summary,
        "cross_prompt_iou_mean": cross_prompt_iou_mean,
        "pneumonia_vs_opacity": {
            "mask_iou_pneu_fluffy_mean": mean_std(pneu_opac_iou)[0],
            "mask_iou_pneu_airspace_mean": mean_std(pneu_air_iou)[0],
            "mask_iou_fluffy_airspace_mean": mean_std(fluffy_air_iou)[0],
            "dice_bias_pneu_minus_fluffy": bias_pneu_fluffy,
            "dice_bias_pneu_minus_airspace": bias_pneu_air,
        },
        "neg_eval": {
            "n": neg_n,
            "empty_acc_neg0": neg_empty["neg0"] / max(1, neg_n),
            "empty_acc_neg1": neg_empty["neg1"] / max(1, neg_n),
        },
        "text_ignored_flag": text_ignored,
        "ignore_iou_thresh": args.ignore_iou_thresh,
        "n_failure_cases": len(failures),
        "failure_rate": len(failures) / max(1, n),
        "failures_top": failures[:30],
        "fig_dir": str(fig_dir),
        "conclusion": None,
    }

    # narrative conclusion
    if text_ignored:
        payload["conclusion"] = (
            "TEXT_COLLAPSE: masks barely change across location/pneumonia/opacity prompts "
            f"(mean pairwise IoU={cross_prompt_iou_mean:.3f} ≥ {args.ignore_iou_thresh}). "
            "Recommend contrastive same-image multi-prompt loss + neg sampling."
        )
    elif cross_prompt_iou_mean > 0.85:
        payload["conclusion"] = (
            "WEAK_CONTROL: prompts induce only small mask changes "
            f"(mean pairwise IoU={cross_prompt_iou_mean:.3f}). "
            "Pneumonia vs opacity Dice bias="
            f"{bias_pneu_fluffy:+.4f}."
        )
    else:
        payload["conclusion"] = (
            "TEXT_SENSITIVE: prompts change predictions "
            f"(mean pairwise IoU={cross_prompt_iou_mean:.3f}). "
            f"Pneu−fluffy Dice bias={bias_pneu_fluffy:+.4f}."
        )

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: payload[k] for k in (
        "cross_prompt_iou_mean","text_ignored_flag","n_failure_cases","failure_rate",
        "pneumonia_vs_opacity","neg_eval","conclusion"
    )}, indent=2))
    print(f"Wrote {out}", flush=True)
    print(f"Figures → {fig_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
