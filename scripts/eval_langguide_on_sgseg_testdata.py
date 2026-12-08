#!/usr/bin/env python3
"""Score a LanGuide (LG_Med) checkpoint on SGSeg's QaTa test split + metrics.

Weights cannot load into SGSegWrapper (missing detector/gen heads).
This script:
  - loads LanGuideMedSegWrapper from LG_Med
  - iterates SGSeg's test DataLoader (same n=2113 images / captions)
  - aggregates seg_acc / dice / MIoU with the same torchmetrics SGSeg uses

Example:
  python scripts/eval_langguide_on_sgseg_testdata.py \\
    --ckpt /root/LG_Med/save_model/base_pct100_best.ckpt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchmetrics import Accuracy, Dice
from torchmetrics.classification import BinaryJaccardIndex
from transformers import AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--lg_root", default="/root/LG_Med")
    p.add_argument("--sgseg_root", default="/root/autodl-tmp/SGSeg")
    p.add_argument("--ckpt", required=True, help="LanGuide Lightning ckpt")
    p.add_argument(
        "--lg_config",
        default="/root/LG_Med/config/training.yaml",
        help="LG_Med yaml (bert/vision paths, image size)",
    )
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--out", default=None)
    return p.parse_args()


def tokenize_captions(tokenizer, captions, device, max_length=24):
    ids, masks = [], []
    for cap in captions:
        out = tokenizer.encode_plus(
            "" if cap is None else str(cap),
            padding="max_length",
            max_length=max_length,
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        ids.append(out["input_ids"].squeeze(0))
        masks.append(out["attention_mask"].squeeze(0))
    return {
        "input_ids": torch.stack(ids, 0).to(device),
        "attention_mask": torch.stack(masks, 0).to(device),
    }


@torch.no_grad()
def main():
    args = parse_args()
    lg_root = Path(args.lg_root).resolve()
    sg_root = Path(args.sgseg_root).resolve()

    # --- load LanGuide from LG_Med ---
    sys.path = [p for p in sys.path if "SGSeg" not in p and "LanGuide" not in p]
    sys.path.insert(0, str(lg_root))
    os.chdir(lg_root)

    import utils.config as lg_config
    from engine.wrapper import LanGuideMedSegWrapper

    lg_cfg = lg_config.load_cfg_from_cfg_file(str(args.lg_config))
    # local lib paths relative to LG_Med
    model = LanGuideMedSegWrapper(lg_cfg)
    blob = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(blob["state_dict"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)

    tokenizer = AutoTokenizer.from_pretrained(lg_cfg.bert_type, trust_remote_code=True)

    # --- SGSeg test set (chdir for relative data paths) ---
    sys.path.insert(0, str(sg_root))
    os.chdir(sg_root)
    import utils.config as sg_config
    from utils.dataset import QaTa as SGSegQaTa

    sg_cfg = sg_config.load_cfg_from_cfg_file(str(sg_root / "config" / "local.yaml"))
    ds = SGSegQaTa(
        ann_path=sg_cfg.test_ann_path,
        root_path=sg_cfg.test_root_path,
        tokenizer=sg_cfg.bert_type,
        image_size=sg_cfg.image_size,
        mode="test",
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True
    )

    metrics = {
        "seg_acc": Accuracy(task="binary").to(device),
        "dice": Dice().to(device),
        "MIoU": BinaryJaccardIndex().to(device),
    }

    n = 0
    print(f"[eval] LanGuide ckpt={args.ckpt}", flush=True)
    print(f"[eval] SGSeg test ann={sg_cfg.test_ann_path} root={sg_cfg.test_root_path}", flush=True)

    for batch in loader:
        x, y = batch
        image = x[0].to(device)
        captions = x[1]  # tuple/list of strings
        if isinstance(captions, torch.Tensor):
            raise TypeError("expected raw caption strings from SGSeg QaTa")
        captions = list(captions)
        y = y.to(device)

        # LanGuide expects RGB; SGSeg may give 1ch
        if image.shape[1] == 1:
            image = image.repeat(1, 3, 1, 1)

        text = tokenize_captions(tokenizer, captions, device)
        preds = model.model.forward([image, text])
        if isinstance(preds, (tuple, list)):
            preds = preds[0]

        for m in metrics.values():
            m.update(preds, y)
        n += y.shape[0]

    out_metrics = {k: float(v.compute().item()) for k, v in metrics.items()}
    result = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": "langguide_weights_on_sgseg_testdata",
        "ckpt": str(Path(args.ckpt).resolve()),
        "lg_config": str(args.lg_config),
        "n_test": n,
        "text": "gt_caption_from_sgseg_annotation",
        "test_metrics": out_metrics,
        "note": "Cannot load into SGSegWrapper; scored with SGSeg test loader + same seg metrics.",
    }
    print(
        f"  seg_acc={out_metrics['seg_acc']:.4f}  "
        f"dice={out_metrics['dice']:.4f}  MIoU={out_metrics['MIoU']:.4f}  n={n}",
        flush=True,
    )

    out = Path(args.out) if args.out else lg_root / "outputs/matrix_logs" / (
        f"langguide_on_sgseg_test_{Path(args.ckpt).stem}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"[eval] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
