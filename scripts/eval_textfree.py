"""Clean single-forward evaluation for LG_Med (valid or test).

Reports:
  - micro_dice : global 2*TP / (2*TP + FP + FN) over all pixels
  - mean_dice  : per-image Dice averaged across samples
  - mean_iou   : per-image IoU averaged across samples
  - tm_dice    : torchmetrics Dice (matches train.py val_dice)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchmetrics import Dice
from torchmetrics.classification import BinaryJaccardIndex

import utils.config as config
from engine.wrapper import LanGuideMedSegWrapper
from utils.dataset import QaTa


@torch.no_grad()
def run_eval(
    cfg_path: str,
    ckpt_path: str,
    split: str = "valid",
    csv_override: str | None = None,
    empty_text: bool = False,
    batch_size: int = 16,
    num_workers: int = 4,
    spalex_lexicon_path: str | None = None,
    spalex_spatial_mode: str | None = None,
    spalex_learnable_lexicon: int | None = None,
    spalex_use_lexicon: int | None = None,
):
    cfg = config.load_cfg_from_cfg_file(cfg_path)
    if spalex_lexicon_path:
        cfg.spalex_lexicon_path = spalex_lexicon_path
    if spalex_spatial_mode:
        cfg.spalex_spatial_mode = spalex_spatial_mode
    if spalex_learnable_lexicon is not None:
        cfg.spalex_learnable_lexicon = bool(spalex_learnable_lexicon)
    if spalex_use_lexicon is not None:
        cfg.spalex_use_lexicon = bool(spalex_use_lexicon)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if split == "valid":
        csv_path = csv_override or cfg.train_csv_path
        root_path = cfg.train_root_path
    elif split == "test":
        csv_path = csv_override or cfg.test_csv_path
        root_path = cfg.test_root_path
    else:
        raise ValueError(f"split must be valid|test, got {split}")

    ds = QaTa(
        csv_path=csv_path,
        root_path=root_path,
        tokenizer=cfg.bert_type,
        image_size=cfg.image_size,
        mode=split,
    )
    if empty_text:
        ds.caption_list = [""] * len(ds.caption_list)
        for fam in ds.family_captions:
            ds.family_captions[fam] = [""] * len(ds.family_captions[fam])

    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = LanGuideMedSegWrapper(cfg)
    blob = torch.load(ckpt_path, map_location="cpu")
    sd = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model = model.to(device).eval()

    tm_dice = Dice().to(device)
    tm_iou = BinaryJaccardIndex().to(device)

    tp_sum = 0.0
    fp_sum = 0.0
    fn_sum = 0.0
    per_img_dice = []
    per_img_iou = []

    for x, y in dl:
        image, text = x
        image = image.to(device)
        if isinstance(text, dict):
            text = {k: v.to(device) for k, v in text.items()}
        y = y.to(device)

        preds = model([image, text])
        if isinstance(preds, (tuple, list)):
            preds = preds[0]

        tm_dice.update(preds, y.int())
        tm_iou.update(preds, y.int())

        pb = (preds > 0.5).float()
        yb = (y > 0.5).float()
        tp = (pb * yb).sum(dim=(1, 2, 3))
        fp = (pb * (1.0 - yb)).sum(dim=(1, 2, 3))
        fn = ((1.0 - pb) * yb).sum(dim=(1, 2, 3))

        tp_sum += tp.sum().item()
        fp_sum += fp.sum().item()
        fn_sum += fn.sum().item()

        d_i = (2.0 * tp + 1e-6) / (2.0 * tp + fp + fn + 1e-6)
        u_i = (tp + 1e-6) / (tp + fp + fn + 1e-6)
        per_img_dice.extend(d_i.cpu().tolist())
        per_img_iou.extend(u_i.cpu().tolist())

    micro_dice = (2.0 * tp_sum) / max(2.0 * tp_sum + fp_sum + fn_sum, 1e-6)
    res = {
        "ckpt": ckpt_path,
        "cfg": cfg_path,
        "split": split,
        "n": len(ds),
        "empty_text": empty_text,
        "micro_dice": round(micro_dice, 5),
        "mean_dice": round(float(np.mean(per_img_dice)), 5),
        "mean_iou": round(float(np.mean(per_img_iou)), 5),
        "tm_dice": round(tm_dice.compute().item(), 5),
        "tm_iou": round(tm_iou.compute().item(), 5),
        "missing": len(missing),
        "unexpected": len(unexpected),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="./config/training.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--csv", default=None)
    ap.add_argument("--empty_text", action="store_true")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--spalex_lexicon_path", default=None)
    ap.add_argument("--spalex_spatial_mode", default=None)
    ap.add_argument("--spalex_learnable_lexicon", type=int, default=None, choices=[0, 1])
    ap.add_argument("--spalex_use_lexicon", type=int, default=None, choices=[0, 1])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    res = run_eval(
        args.config,
        args.ckpt,
        split=args.split,
        csv_override=args.csv,
        empty_text=args.empty_text,
        batch_size=args.batch_size,
        spalex_lexicon_path=args.spalex_lexicon_path,
        spalex_spatial_mode=args.spalex_spatial_mode,
        spalex_learnable_lexicon=args.spalex_learnable_lexicon,
        spalex_use_lexicon=args.spalex_use_lexicon,
    )
    print(json.dumps(res, ensure_ascii=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
