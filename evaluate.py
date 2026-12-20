import argparse
import json
from pathlib import Path

import numpy as np
import torch
from monai.metrics import HausdorffDistanceMetric
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from torchmetrics import Accuracy, Dice
from torchmetrics.classification import BinaryJaccardIndex

from engine.wrapper import LanGuideMedSegWrapper
from utils.dataset import QaTa
import utils.config as config


def get_parser():
    parser = argparse.ArgumentParser(
        description="Language-guide Medical Image Segmentation"
    )
    parser.add_argument(
        "--config", default="./config/training.yaml", type=str, help="config file"
    )
    parser.add_argument(
        "--ckpt",
        default="./save_model/medseg.ckpt",
        type=str,
        help="checkpoint path (default: ./save_model/medseg.ckpt)",
    )
    parser.add_argument(
        "--test_csv",
        default=None,
        type=str,
        help="override DATA.test_csv_path (match training text condition)",
    )
    parser.add_argument(
        "--out_json",
        default=None,
        type=str,
        help="optional path to write metrics JSON",
    )
    parser.add_argument(
        "--neg_eval_n",
        default=0,
        type=int,
        help="if >0, also run separate NegEval (empty GT + neg prompt) on N train images",
    )
    parser.add_argument(
        "--neg_prompt",
        default="No pulmonary infection.",
        type=str,
        help="caption used for NegEval / empty-mask accuracy",
    )
    parser.add_argument(
        "--empty_thresh",
        default=0.001,
        type=float,
        help="pred foreground ratio < thresh ⇒ counted as empty (NegEval)",
    )
    parser.add_argument(
        "--model_variant",
        default=None,
        type=str,
        help="override MODEL.model_variant (e.g. bound_prior)",
    )

    args = parser.parse_args()
    assert args.config is not None
    cfg = config.load_cfg_from_cfg_file(args.config)
    cfg._ckpt = args.ckpt
    cfg._out_json = args.out_json
    cfg._neg_eval_n = int(args.neg_eval_n or 0)
    cfg._neg_prompt = args.neg_prompt
    cfg._empty_thresh = float(args.empty_thresh)
    if args.test_csv:
        cfg.test_csv_path = args.test_csv
    if args.model_variant:
        cfg.model_variant = args.model_variant

    return cfg


@torch.no_grad()
def _extended_metrics(model, dl, device, empty_thresh=0.001):
    """Acc / Dice / Jaccard / HD95 (+ empty-mask rate if any empty GT)."""
    model.eval()
    acc_m = Accuracy(task="binary").to(device)
    dice_m = Dice().to(device)
    jac_m = BinaryJaccardIndex().to(device)
    hd_m = HausdorffDistanceMetric(
        include_background=False, percentile=95.0, reduction="mean"
    )

    empty_gt = 0
    empty_correct = 0
    n_seen = 0

    for batch in dl:
        x, y = batch
        # x = [image, text]
        image, text = x
        image = image.to(device)
        if isinstance(text, dict):
            text = {k: v.to(device) for k, v in text.items()}
        y = y.to(device)
        preds = model([image, text])
        if isinstance(preds, (tuple, list)):
            preds = preds[0]

        pred_bin = (preds > 0.5).float()
        acc_m.update(pred_bin, y)
        dice_m.update(pred_bin, y)
        jac_m.update(pred_bin, y)

        # HD95 expects (B,1,H,W) one-hot-ish binary
        try:
            hd_m(pred_bin, y)
        except Exception:
            pass

        # per-sample empty GT handling
        for i in range(y.shape[0]):
            n_seen += 1
            gt_sum = float(y[i].sum().item())
            pred_ratio = float(pred_bin[i].mean().item())
            if gt_sum < 1.0:
                empty_gt += 1
                if pred_ratio < empty_thresh:
                    empty_correct += 1

    metrics = {
        "test_acc": float(acc_m.compute().item()),
        "test_dice": float(dice_m.compute().item()),
        "test_MIoU": float(jac_m.compute().item()),
    }
    try:
        hd = hd_m.aggregate()
        metrics["test_hd95"] = float(hd.item() if hasattr(hd, "item") else float(hd))
    except Exception:
        metrics["test_hd95"] = None

    metrics["n_test"] = n_seen
    metrics["n_empty_gt"] = empty_gt
    metrics["empty_mask_acc"] = (
        float(empty_correct / empty_gt) if empty_gt > 0 else None
    )
    return metrics


@torch.no_grad()
def _neg_eval(model, args, device, n=200, prompt="No pulmonary infection.", thresh=0.001):
    """Separate NegEval: real train images, forced empty GT + negative text.

    Not mixed into the official test set. Reports empty-mask correctness only.
    """
    ds = QaTa(
        csv_path=args.train_csv_path,
        root_path=args.train_root_path,
        tokenizer=args.bert_type,
        image_size=args.image_size,
        mode="train",
        train_data_pct=100,
        subset_seed=getattr(args, "subset_seed", 42),
        neg_sample_ratio=0.0,
    )
    n = min(int(n), len(ds))
    rng = np.random.RandomState(getattr(args, "subset_seed", 42) + 99)
    idxs = rng.choice(len(ds), size=n, replace=False).tolist()

    model.eval()
    correct = 0
    pred_ratios = []
    for idx in idxs:
        (image_text, _gt) = ds[idx]
        image, _text = image_text
        # re-encode negative prompt
        token, mask = ds._encode_caption(prompt)
        text = {
            "input_ids": token.squeeze(0).unsqueeze(0).to(device),
            "attention_mask": mask.squeeze(0).unsqueeze(0).to(device),
        }
        image = image.unsqueeze(0).to(device)
        preds = model([image, text])
        if isinstance(preds, (tuple, list)):
            preds = preds[0]
        pred_bin = (preds > 0.5).float()
        ratio = float(pred_bin.mean().item())
        pred_ratios.append(ratio)
        if ratio < thresh:
            correct += 1

    return {
        "n": n,
        "empty_mask_acc": float(correct / n) if n else None,
        "pred_fg_ratio_mean": float(np.mean(pred_ratios)) if pred_ratios else None,
        "pred_fg_ratio_p95": float(np.percentile(pred_ratios, 95)) if pred_ratios else None,
        "neg_prompt": prompt,
        "empty_thresh": thresh,
        "note": "synthetic empty-GT NegEval on train images; NOT official test",
    }


if __name__ == "__main__":

    args = get_parser()

    model = LanGuideMedSegWrapper(args)

    ckpt_path = getattr(args, "_ckpt", "./save_model/medseg.ckpt")
    print(f"[eval] loading {ckpt_path}", flush=True)
    checkpoint = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    model.load_state_dict(checkpoint, strict=True)

    ds_test = QaTa(
        csv_path=args.test_csv_path,
        root_path=args.test_root_path,
        tokenizer=args.bert_type,
        image_size=args.image_size,
        mode="test",
        text_slots=bool(getattr(args, "text_slots", False)),
        neg_sample_ratio=0.0,
    )
    dl_test = DataLoader(
        ds_test, batch_size=args.valid_batch_size, shuffle=False, num_workers=8
    )

    # Lightning path keeps historical Acc/Dice/Jaccard print format
    trainer = pl.Trainer(accelerator="gpu", devices=1)
    model.eval()
    trainer.test(model, dl_test)

    # Extended metrics (HD95 + empty-mask on official test if any)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    ext = _extended_metrics(
        model, dl_test, device, empty_thresh=getattr(args, "_empty_thresh", 0.001)
    )
    print("[eval] extended:", ext, flush=True)

    neg = None
    if getattr(args, "_neg_eval_n", 0) > 0:
        neg = _neg_eval(
            model,
            args,
            device,
            n=args._neg_eval_n,
            prompt=getattr(args, "_neg_prompt", "No pulmonary infection."),
            thresh=getattr(args, "_empty_thresh", 0.001),
        )
        print("[eval] NegEval:", neg, flush=True)

    payload = {
        "ckpt": ckpt_path,
        "config": getattr(args, "_config_path", None)
        or getattr(args, "config", None),
        "test_csv": args.test_csv_path,
        "n_test": len(ds_test),
        "test_metrics": ext,
        "neg_eval": neg,
    }
    out_json = getattr(args, "_out_json", None)
    if out_json:
        path = Path(out_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2))
        print(f"[eval] wrote {path}", flush=True)
