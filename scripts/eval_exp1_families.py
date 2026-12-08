#!/usr/bin/env python3
"""Evaluate an Exp1 checkpoint: overall + per-prompt-family + NegEval.

Writes JSON with Acc/Dice/Jaccard/HD95 and empty-mask accuracy.
Does not mix synthetic negatives into the official test metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from monai.metrics import HausdorffDistanceMetric
from torch.utils.data import DataLoader
from torchmetrics import Accuracy, Dice
from torchmetrics.classification import BinaryJaccardIndex

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.wrapper import LanGuideMedSegWrapper  # noqa: E402
from utils.dataset import DEFAULT_NEG_PROMPTS, FAMILY_COLUMNS, QaTa  # noqa: E402
import utils.config as config  # noqa: E402


@torch.no_grad()
def run_loader(model, dl, device, empty_thresh=0.001):
    model.eval()
    acc_m = Accuracy(task="binary").to(device)
    dice_m = Dice().to(device)
    jac_m = BinaryJaccardIndex().to(device)
    hd_m = HausdorffDistanceMetric(
        include_background=False, percentile=95.0, reduction="mean"
    )
    n = 0
    empty_gt = 0
    empty_ok = 0
    for batch in dl:
        x, y = batch
        image, text = x
        image = image.to(device)
        text = {k: v.to(device) for k, v in text.items()}
        y = y.to(device)
        preds = model([image, text])
        if isinstance(preds, (tuple, list)):
            preds = preds[0]
        pred_bin = (preds > 0.5).float()
        acc_m.update(pred_bin, y)
        dice_m.update(pred_bin, y)
        jac_m.update(pred_bin, y)
        try:
            hd_m(pred_bin, y)
        except Exception:
            pass
        for i in range(y.shape[0]):
            n += 1
            if float(y[i].sum().item()) < 1.0:
                empty_gt += 1
                if float(pred_bin[i].mean().item()) < empty_thresh:
                    empty_ok += 1
    out = {
        "n": n,
        "acc": float(acc_m.compute().item()),
        "dice": float(dice_m.compute().item()),
        "jaccard": float(jac_m.compute().item()),
        "hd95": None,
        "empty_gt": empty_gt,
        "empty_mask_acc": (float(empty_ok / empty_gt) if empty_gt else None),
    }
    try:
        hd = hd_m.aggregate()
        out["hd95"] = float(hd.item() if hasattr(hd, "item") else float(hd))
    except Exception:
        pass
    return out


@torch.no_grad()
def neg_eval(model, args, device, n=200, thresh=0.001):
    ds = QaTa(
        csv_path=args.train_csv_path,
        root_path=args.train_root_path,
        tokenizer=args.bert_type,
        image_size=args.image_size,
        mode="train",
        prompt_families="location",
        neg_sample_ratio=0.0,
    )
    n = min(n, len(ds))
    rng = np.random.RandomState(getattr(args, "subset_seed", 42) + 99)
    idxs = rng.choice(len(ds), size=n, replace=False)
    prompts = list(DEFAULT_NEG_PROMPTS)
    model.eval()
    ok = 0
    ratios = []
    for j, idx in enumerate(idxs):
        (pair, _gt) = ds[int(idx)]
        image, _ = pair
        prompt = prompts[j % len(prompts)]
        token, mask = ds._encode_caption(prompt)
        text = {
            "input_ids": token.squeeze(0).unsqueeze(0).to(device),
            "attention_mask": mask.squeeze(0).unsqueeze(0).to(device),
        }
        image = image.unsqueeze(0).to(device)
        preds = model([image, text])
        if isinstance(preds, (tuple, list)):
            preds = preds[0]
        ratio = float((preds > 0.5).float().mean().item())
        ratios.append(ratio)
        if ratio < thresh:
            ok += 1
    return {
        "n": n,
        "empty_mask_acc": float(ok / n),
        "pred_fg_ratio_mean": float(np.mean(ratios)),
        "pred_fg_ratio_p95": float(np.percentile(ratios, 95)),
        "note": "NegEval on train images + negative text + empty-GT criterion; NOT official test",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument(
        "--families",
        default="location,disease,opacity,reason",
        help="comma list to evaluate separately on official test",
    )
    ap.add_argument("--neg_eval_n", type=int, default=200)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--batch_size", type=int, default=None)
    args_cli = ap.parse_args()

    cfg = config.load_cfg_from_cfg_file(args_cli.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LanGuideMedSegWrapper(cfg)
    ckpt = torch.load(args_cli.ckpt, map_location="cpu")["state_dict"]
    model.load_state_dict(ckpt, strict=True)
    model.to(device)
    model.eval()

    bs = int(args_cli.batch_size or cfg.valid_batch_size)
    families = [x.strip() for x in args_cli.families.split(",") if x.strip()]

    by_family = {}
    for fam in families:
        col = FAMILY_COLUMNS.get(fam)
        if col and col not in __import__("pandas").read_csv(cfg.test_csv_path, nrows=1).columns:
            if fam != "location":
                print(f"[skip] family {fam}: column missing", flush=True)
                continue
        ds = QaTa(
            csv_path=cfg.test_csv_path,
            root_path=cfg.test_root_path,
            tokenizer=cfg.bert_type,
            image_size=cfg.image_size,
            mode="test",
            prompt_families=fam,
            neg_sample_ratio=0.0,
        )
        ds.set_fixed_family(fam if fam in ds.family_captions else list(ds.family_captions)[0])
        dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4)
        metrics = run_loader(model, dl, device)
        by_family[fam] = metrics
        print(f"[family={fam}] {metrics}", flush=True)

    # overall = mean of available positive families (equal weight)
    keys = [k for k in families if k in by_family]
    overall = {}
    if keys:
        for mkey in ("acc", "dice", "jaccard", "hd95"):
            vals = [by_family[k][mkey] for k in keys if by_family[k].get(mkey) is not None]
            overall[mkey] = float(np.mean(vals)) if vals else None
        overall["n"] = by_family[keys[0]]["n"]
        # also report location-only as primary official score
        overall["primary_family"] = "location"
        overall["primary"] = by_family.get("location")

    neg = None
    if args_cli.neg_eval_n > 0:
        neg = neg_eval(model, cfg, device, n=args_cli.neg_eval_n)
        print(f"[NegEval] {neg}", flush=True)

    payload = {
        "ckpt": args_cli.ckpt,
        "config": args_cli.config,
        "overall": overall,
        "by_family": by_family,
        "neg_eval": neg,
    }
    out = Path(args_cli.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
