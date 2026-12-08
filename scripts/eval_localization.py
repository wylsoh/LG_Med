#!/usr/bin/env python3
"""Localization-focused metrics (de-emphasize fine boundary Dice).

Reports whether the model puts the lesion in the right place, not how
tightly the mask hugs the GT contour.

Primary metrics
---------------
- hit_any          : Pred ∩ GT nonempty
- hit_cent_in_gt   : Pred centroid falls inside GT
- hit_gt_cent_in_pr: GT centroid falls inside Pred
- cent_dist_norm   : ||c_pred - c_gt|| / image diagonal  (lower better)
- bbox_iou         : IoU of axis-aligned bounding boxes
- coarse_iou_NxN   : IoU after max-pooling masks to N×N (default 8)
- side_acc         : left / right / both laterality agreement

Dice / Jaccard are still logged for reference but are not the ranking target.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import utils.config as config
from engine.wrapper import LanGuideMedSegWrapper
from utils.dataset import QaTa


def dice_np(p, g):
    p = p.astype(bool)
    g = g.astype(bool)
    s = p.sum() + g.sum()
    return float(2 * (p & g).sum() / s) if s else 1.0


def centroid(m: np.ndarray):
    ys, xs = np.where(m.astype(bool))
    if len(ys) == 0:
        return None
    return np.array([ys.mean(), xs.mean()], dtype=np.float64)


def bbox(m: np.ndarray):
    ys, xs = np.where(m.astype(bool))
    if len(ys) == 0:
        return None
    return int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1


def bbox_iou(a, b):
    if a is None or b is None:
        return 0.0 if (a is not None or b is not None) else 1.0
    y0 = max(a[0], b[0])
    x0 = max(a[1], b[1])
    y1 = min(a[2], b[2])
    x1 = min(a[3], b[3])
    inter = max(0, y1 - y0) * max(0, x1 - x0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union else 1.0


def coarse_iou(p, g, n: int = 8):
    """Max-pool binary masks to n×n then IoU — ignores fine edges."""
    p = p.astype(np.float32)
    g = g.astype(np.float32)
    H, W = p.shape
    # block reduce
    def reduce(m):
        # pad to multiple of n
        ph = (n - H % n) % n
        pw = (n - W % n) % n
        if ph or pw:
            m = np.pad(m, ((0, ph), (0, pw)), mode="constant")
        hh, ww = m.shape
        m = m.reshape(n, hh // n, n, ww // n).max(axis=(1, 3))
        return m > 0.5

    pb, gb = reduce(p), reduce(g)
    inter = (pb & gb).sum()
    union = (pb | gb).sum()
    return float(inter / union) if union else 1.0


def side_label(m: np.ndarray, mid: float | None = None):
    """Return 'L' / 'R' / 'B' / 'E' based on mask mass vs image midline.
    Convention: image-left = patient's right anatomically; we only care consistency.
    """
    ys, xs = np.where(m.astype(bool))
    if len(xs) == 0:
        return "E"
    if mid is None:
        mid = m.shape[1] / 2.0
    left = (xs < mid).sum()
    right = (xs >= mid).sum()
    tot = left + right
    if tot == 0:
        return "E"
    if left / tot >= 0.7:
        return "L"
    if right / tot >= 0.7:
        return "R"
    return "B"


def loc_metrics_one(pr: np.ndarray, gt: np.ndarray, coarse_n: int = 8):
    pr = pr.astype(bool)
    gt = gt.astype(bool)
    H, W = gt.shape
    diag = float(np.hypot(H, W))

    hit_any = bool((pr & gt).any()) if (pr.any() or gt.any()) else True
    c_pr, c_gt = centroid(pr), centroid(gt)

    hit_cent_in_gt = False
    hit_gt_cent_in_pr = False
    cent_dist = None
    if c_pr is not None and c_gt is not None:
        y, x = int(round(c_pr[0])), int(round(c_pr[1]))
        y = min(max(y, 0), H - 1)
        x = min(max(x, 0), W - 1)
        hit_cent_in_gt = bool(gt[y, x])
        y2, x2 = int(round(c_gt[0])), int(round(c_gt[1]))
        y2 = min(max(y2, 0), H - 1)
        x2 = min(max(x2, 0), W - 1)
        hit_gt_cent_in_pr = bool(pr[y2, x2])
        cent_dist = float(np.linalg.norm(c_pr - c_gt) / diag)
    elif c_pr is None and c_gt is None:
        cent_dist = 0.0
        hit_cent_in_gt = True
        hit_gt_cent_in_pr = True
    else:
        # one empty — maximal miss
        cent_dist = 1.0

    biou = bbox_iou(bbox(pr), bbox(gt))
    ciou = coarse_iou(pr, gt, n=coarse_n)
    side_ok = side_label(pr) == side_label(gt)
    # soft localization success: bbox IoU>=0.3 OR centroid in GT OR cent_dist < 0.15
    soft_hit = bool(
        biou >= 0.3
        or hit_cent_in_gt
        or (cent_dist is not None and cent_dist < 0.15)
    )

    return {
        "dice": dice_np(pr, gt),
        "hit_any": float(hit_any),
        "hit_cent_in_gt": float(hit_cent_in_gt),
        "hit_gt_cent_in_pr": float(hit_gt_cent_in_pr),
        "cent_dist_norm": cent_dist,
        "bbox_iou": biou,
        "coarse_iou": ciou,
        "side_acc": float(side_ok),
        "soft_loc_hit": float(soft_hit),
    }


def load_model(cfg_path, ckpt_path, device):
    cfg = config.load_cfg_from_cfg_file(cfg_path)
    model = LanGuideMedSegWrapper(cfg)
    sd = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, cfg


@torch.no_grad()
def eval_model(model, ds, device, max_n: int, bs: int, coarse_n: int):
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=True)
    rows = []
    seen = 0
    for batch in dl:
        if seen >= max_n:
            break
        x, y = batch
        image, text = x
        image = image.to(device, non_blocking=True)
        text = {k: v.to(device, non_blocking=True) for k, v in text.items()}
        y = y.to(device)
        pred = model([image, text])
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
        if pred.ndim == 4:
            pred = pred[:, 0]
        if y.ndim == 4:
            y = y[:, 0]
        pr = (pred > 0.5).float()
        for i in range(image.shape[0]):
            if seen >= max_n:
                break
            m = loc_metrics_one(pr[i].cpu().numpy(), y[i].cpu().numpy(), coarse_n=coarse_n)
            m["idx"] = seen
            rows.append(m)
            seen += 1
    return rows


def aggregate(rows):
    keys = [
        "dice",
        "hit_any",
        "hit_cent_in_gt",
        "hit_gt_cent_in_pr",
        "cent_dist_norm",
        "bbox_iou",
        "coarse_iou",
        "side_acc",
        "soft_loc_hit",
    ]
    out = {"n": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows if r[k] is not None]
        arr = np.asarray(vals, dtype=np.float64)
        out[k] = {
            "mean": float(arr.mean()) if len(arr) else None,
            "median": float(np.median(arr)) if len(arr) else None,
        }
    # ranking score: emphasize localization, soft-weight dice
    # higher better
    out["loc_score"] = float(
        0.30 * out["soft_loc_hit"]["mean"]
        + 0.20 * out["hit_cent_in_gt"]["mean"]
        + 0.15 * out["hit_any"]["mean"]
        + 0.15 * out["bbox_iou"]["mean"]
        + 0.10 * out["coarse_iou"]["mean"]
        + 0.10 * out["side_acc"]["mean"]
        - 0.20 * out["cent_dist_norm"]["mean"]  # penalty
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./experiments/loc_eval")
    ap.add_argument("--max-n", type=int, default=512)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--coarse-n", type=int, default=8)
    ap.add_argument(
        "--models",
        nargs="*",
        default=[
            "mix00:./config/training_exp3_mix00.yaml:./save_model/exp2_a1_imagenet_best.ckpt",
            "mix15:./config/training_exp3_mix15.yaml:./save_model/exp3_mix15_best.ckpt",
            "exp4_d2:./config/training_exp4_d2.yaml:./save_model/exp4_d2_best.ckpt",
        ],
    )
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[loc] device={device} max_n={args.max_n}", flush=True)

    # dataset from first model config (shared QaTa test)
    _tag, cfg0, ckpt0 = args.models[0].split(":", 2)
    cfg = config.load_cfg_from_cfg_file(cfg0)

    ds = QaTa(
        csv_path=cfg.test_csv_path,
        root_path=cfg.test_root_path,
        tokenizer=cfg.bert_type,
        image_size=cfg.image_size,
        mode="test",
        prompt_families="location",
        neg_sample_ratio=0.0,
    )
    ds.set_fixed_family("location")

    summary = {}
    for spec in args.models:
        tag, cfg_path, ckpt = spec.split(":", 2)
        print(f"[loc] eval {tag} …", flush=True)
        model, _cfg = load_model(cfg_path, ckpt, device)
        rows = eval_model(model, ds, device, args.max_n, args.bs, args.coarse_n)
        agg = aggregate(rows)
        summary[tag] = agg
        (out / f"{tag}_per_image.json").write_text(json.dumps(rows))
        print(
            f"[loc] {tag}: soft_loc={agg['soft_loc_hit']['mean']:.3f} "
            f"cent_in_gt={agg['hit_cent_in_gt']['mean']:.3f} "
            f"bbox_iou={agg['bbox_iou']['mean']:.3f} "
            f"cent_dist={agg['cent_dist_norm']['mean']:.3f} "
            f"dice%={100.0 * agg['dice']['mean']:.1f} "
            f"loc_score={agg['loc_score']:.3f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    # markdown table (Dice as %)
    lines = [
        "# Localization evaluation (boundary-deemphasized)",
        "",
        f"n={args.max_n} · coarse={args.coarse_n}×{args.coarse_n} · soft_loc = bboxIoU≥0.3 OR centroid∈GT OR cent_dist<0.15",
        "**Dice (ref) 单位：%**",
        "",
        "| Model | soft_loc↑ | cent∈GT↑ | hit_any↑ | bbox_IoU↑ | coarse_IoU↑ | side_acc↑ | cent_dist↓ | Dice% (ref) | loc_score↑ |",
        "|-------|----------:|---------:|---------:|----------:|------------:|----------:|-----------:|------------:|-----------:|",
    ]
    for tag, agg in summary.items():
        lines.append(
            "| {tag} | {sl:.3f} | {cg:.3f} | {ha:.3f} | {bi:.3f} | {ci:.3f} | {sa:.3f} | {cd:.3f} | **{di:.1f}** | **{ls:.3f}** |".format(
                tag=tag,
                sl=agg["soft_loc_hit"]["mean"],
                cg=agg["hit_cent_in_gt"]["mean"],
                ha=agg["hit_any"]["mean"],
                bi=agg["bbox_iou"]["mean"],
                ci=agg["coarse_iou"]["mean"],
                sa=agg["side_acc"]["mean"],
                cd=agg["cent_dist_norm"]["mean"],
                di=100.0 * agg["dice"]["mean"],
                ls=agg["loc_score"],
            )
        )
    lines += [
        "",
        "## Metric meanings",
        "",
        "- **soft_loc**: coarse localization success (main ranking signal)",
        "- **cent∈GT**: predicted mask centroid lands inside GT",
        "- **hit_any**: any pixel overlap",
        "- **bbox_IoU**: box overlap — location/extent without contour fidelity",
        "- **coarse_IoU**: IoU on 8×8 pooled masks — weakens edge precision",
        "- **side_acc**: left/right/both laterality match",
        "- **cent_dist**: normalized centroid distance (lower better)",
        "- **Dice%**: classic overlap ×100（reference only）",
        "",
    ]
    (out / "SUMMARY.md").write_text("\n".join(lines))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines), flush=True)
    print(f"[loc] wrote {out/'SUMMARY.md'}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
