#!/usr/bin/env python3
"""Post-hoc CXAS lung gating on frozen predictions (no retrain).

For each test image: pred & lung_mask → report Dice/IoU vs raw pred.
Default: base_pct25 / rich_pct25 ckpts (low-data priority track).

Usage:
  python scripts/eval_cxas_lung_gate.py --ckpt save_model/base_pct25_best.ckpt \\
    --config config/training.yaml --tag base_pct25
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="./config/training.yaml")
    ap.add_argument("--ckpt", default="./save_model/base_pct25_best.ckpt")
    ap.add_argument("--tag", default="", help="output folder tag (default: ckpt stem)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default="outputs/samples/cxas_lung_gate")
    ap.add_argument("--anatomy-root", default="outputs/anatomy")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.chdir(root)

    import torch
    from torch.utils.data import DataLoader

    import utils.config as config
    from agent_prompt.cxas_io import load_cxas_lung, lung_field_mask_for_bands, stem_from_image_name
    from agent_prompt.metrics import dice_binary, iou_binary
    from engine.wrapper import LanGuideMedSegWrapper
    from utils.dataset import QaTa

    cfg = config.load_cfg_from_cfg_file(args.config)
    tag = args.tag or Path(args.ckpt).stem.replace("_best", "")
    out_dir = Path(args.out_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    class _A:
        pass

    a = _A()
    a.bert_type = cfg.bert_type
    a.vision_type = cfg.vision_type
    a.project_dim = cfg.project_dim
    a.lr = getattr(cfg, "lr", 3e-4)

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    print(f"[cxas-gate] ckpt={args.ckpt} device={device}", flush=True)
    model = LanGuideMedSegWrapper(a)
    blob = torch.load(args.ckpt, map_location="cpu")
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    model.load_state_dict(state, strict=False)
    model.eval().to(device)

    test_csv = cfg.test_csv_path
    if "rich" in Path(args.ckpt).name.lower() or "rich" in Path(args.config).name.lower():
        rich_csv = Path("data/qata_prompt_enriched/test_rich.csv")
        if rich_csv.is_file():
            test_csv = str(rich_csv)

    ds = QaTa(
        csv_path=test_csv,
        root_path=cfg.test_root_path,
        tokenizer=cfg.bert_type,
        image_size=cfg.image_size,
        mode="test",
    )
    n = len(ds) if not args.limit else min(args.limit, len(ds))

    class _Sub(torch.utils.data.Dataset):
        def __init__(self, base, n_):
            self.base, self.n = base, n_

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            return self.base[i]

    loader = DataLoader(_Sub(ds, n), batch_size=args.batch_size, shuffle=False, num_workers=2)

    rows: List[Dict] = []
    miss_anatomy = 0
    idx0 = 0
    with torch.no_grad():
        for batch in loader:
            (imgs, texts), gts = batch
            imgs = imgs.to(device)
            texts = {k: v.to(device) for k, v in texts.items()}
            logits = model([imgs, texts])
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            preds = (torch.sigmoid(logits) > 0.5).float().cpu().numpy()
            gts_np = gts.cpu().numpy()
            bsz = preds.shape[0]
            for i in range(bsz):
                gi = idx0 + i
                name = ds.image_list[gi]
                stem = stem_from_image_name(name)
                gt = gts_np[i]
                pred = preds[i]
                p = (pred.squeeze() > 0.5).astype(np.float32)
                g = (gt.squeeze() > 0.5).astype(np.float32)

                lung_cache = load_cxas_lung(stem, split="test", root=args.anatomy_root, prefer="image")
                if lung_cache is None:
                    miss_anatomy += 1
                    lung = np.ones_like(p)
                    gated = p
                    used_gate = False
                else:
                    lung = lung_field_mask_for_bands(lung_cache, prefer="image")
                    if lung.shape != p.shape:
                        # CXAS often full-res; nearest resize to pred size
                        from PIL import Image

                        lung = np.array(
                            Image.fromarray((lung > 0.5).astype(np.uint8) * 255).resize(
                                (p.shape[1], p.shape[0]), resample=Image.NEAREST
                            ),
                            dtype=np.float32,
                        )
                        lung = (lung > 127).astype(np.float32)
                    gated = p * lung
                    used_gate = True

                dice_raw = dice_binary(p, g)
                dice_gate = dice_binary(gated, g)
                iou_raw = iou_binary(p, g)
                iou_gate = iou_binary(gated, g)
                fp_out = float(((p == 1) & (lung < 0.5)).sum()) / max(1.0, p.size)
                rows.append(
                    {
                        "image": name,
                        "stem": stem,
                        "used_gate": used_gate,
                        "dice_raw": dice_raw,
                        "dice_gated": dice_gate,
                        "delta_dice": dice_gate - dice_raw,
                        "iou_raw": iou_raw,
                        "iou_gated": iou_gate,
                        "fp_outside_lung_frac": fp_out,
                    }
                )
            idx0 += bsz
            if idx0 % 400 < args.batch_size:
                print(f"[cxas-gate] {idx0}/{n}", flush=True)

    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_image.csv", index=False)

    summary = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "ckpt": args.ckpt,
        "config": args.config,
        "tag": tag,
        "n": int(len(df)),
        "miss_anatomy": miss_anatomy,
        "dice_raw_mean": float(df["dice_raw"].mean()),
        "dice_gated_mean": float(df["dice_gated"].mean()),
        "delta_dice_mean": float(df["delta_dice"].mean()),
        "iou_raw_mean": float(df["iou_raw"].mean()),
        "iou_gated_mean": float(df["iou_gated"].mean()),
        "fp_outside_lung_frac_mean": float(df["fp_outside_lung_frac"].mean()),
        "frac_improved": float((df["delta_dice"] > 0).mean()),
        "frac_hurt": float((df["delta_dice"] < 0).mean()),
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[cxas-gate] wrote {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
