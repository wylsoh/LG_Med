#!/usr/bin/env python3
"""Score an SGSeg checkpoint with LG_Med-style torchmetrics (Acc/Dice/MIoU).

SGSeg weights cannot load into LanGuideMedSegWrapper (different heads).
This script loads SGSeg from its own repo, runs QaTa test, and aggregates
the same metrics LG_Med evaluate.py uses:

  Accuracy(task='binary'), Dice(), BinaryJaccardIndex()

Two text protocols:
  --text gen  : self-generated report (SGSeg paper / official test)
  --text gt   : ground-truth Description from CSV (LanGuide-like)

Example:
  python scripts/eval_sgseg_lgmed_metrics.py \\
    --ckpt /root/autodl-tmp/SGSeg/save_model/sgseg.ckpt --text gen,gt
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchmetrics import Accuracy, Dice
from torchmetrics.classification import BinaryJaccardIndex


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sgseg_root", default="/root/autodl-tmp/SGSeg")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--config", default=None, help="default: <sgseg_root>/config/local.yaml")
    p.add_argument("--text", default="gen,gt", help="comma list: gen and/or gt")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--out", default=None, help="metrics json path")
    return p.parse_args()


@torch.no_grad()
def run_protocol(model, loader, device, mode: str):
    """mode: 'gen' | 'gt'"""
    metrics = {
        "acc": Accuracy(task="binary").to(device),
        "dice": Dice().to(device),
        "MIoU": BinaryJaccardIndex().to(device),
    }
    n = 0
    for batch in loader:
        x, y = batch
        # SGSeg QaTa: x = [image, text, label, ...]
        image, text = x[0].to(device), x[1]
        # move text tensors
        if isinstance(text, dict):
            text = {k: v.to(device) for k, v in text.items()}
        y = y.to(device)

        if mode == "gen":
            pred_text = model.gen(image)
            pred_seg, _ = model.model.forward([image, pred_text])
        elif mode == "gt":
            pred_seg, _ = model.model.forward([image, text])
        else:
            raise ValueError(mode)

        # LG_Med / SGSeg both output probabilities already
        for m in metrics.values():
            m.update(pred_seg, y)
        n += y.shape[0]

    out = {k: float(v.compute().item()) for k, v in metrics.items()}
    out["n"] = n
    return out


def main():
    args = _parse_args()
    root = Path(args.sgseg_root).resolve()
    cfg_path = Path(args.config) if args.config else root / "config" / "local.yaml"
    modes = [m.strip() for m in args.text.split(",") if m.strip()]

    # Import SGSeg without picking up LG_Med utils
    sys.path = [p for p in sys.path if "LG_Med" not in p]
    sys.path.insert(0, str(root))

    import utils.config as config
    from engine.wrapper import SGSegWrapper
    from utils.dataset import QaTa

    # local.yaml paths are relative to the SGSeg repo root
    import os

    os.chdir(root)

    cfg = config.load_cfg_from_cfg_file(str(cfg_path.resolve() if cfg_path.is_absolute() else root / cfg_path))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SGSegWrapper(cfg)
    blob = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(blob["state_dict"], strict=True)
    model.eval().to(device)

    ds = QaTa(
        ann_path=cfg.test_ann_path,
        root_path=cfg.test_root_path,
        tokenizer=cfg.bert_type,
        image_size=cfg.image_size,
        mode="test",
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True
    )

    results = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "ckpt": str(Path(args.ckpt).resolve()),
        "config": str(cfg_path),
        "protocol": "lgmed_torchmetrics_on_sgseg",
        "note": "Same Acc/Dice/MIoU classes as LG_Med engine/wrapper.py; not LanGuide weights.",
        "modes": {},
    }
    print(f"[eval] ckpt={args.ckpt}", flush=True)
    for mode in modes:
        print(f"[eval] protocol=text:{mode} …", flush=True)
        metrics = run_protocol(model, loader, device, mode)
        results["modes"][mode] = metrics
        print(
            f"  text={mode:3s}  Acc={metrics['acc']:.4f}  "
            f"Dice={metrics['dice']:.4f}  MIoU={metrics['MIoU']:.4f}  n={metrics['n']}",
            flush=True,
        )

    out = Path(args.out) if args.out else Path("/root/LG_Med/outputs/matrix_logs") / (
        f"sgseg_lgmed_metrics_{Path(args.ckpt).stem}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"[eval] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
