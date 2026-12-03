#!/usr/bin/env python3
"""Paper-style text-granularity + prompt-enhancement inference eval.

Frozen ckpt; swap text only. Reports mean Dice/IoU (per-image) and writes
top-ΔDice qualitative panels (image | GT | preds).

Paper Table 3-style slots (from original Description):
  no_text / nature / quantity / nature_quantity / location / full

Enhancement prompts (when CSV available):
  mask_classic / mask_rich / ssl (optional)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _split_original(text: str) -> Tuple[str, str, str]:
    from agent_prompt.prompt_agent import parse_prompt

    d = parse_prompt(text)
    return d.nature, d.quantity, d.location


def _build_conditions(
    orig: str,
    *,
    classic: Optional[str],
    rich: Optional[str],
    ssl: Optional[str],
) -> Dict[str, str]:
    nature, quantity, location = _split_original(orig)
    loc = location.rstrip(".")
    conds = {
        "no_text": "",
        "nature": f"{nature}.",
        "quantity": f"{quantity}.",
        "nature_quantity": f"{nature}, {quantity}.",
        "location": f"{loc}.",
        "full": orig if orig.endswith(".") else f"{orig}.",
    }
    if classic:
        conds["mask_classic"] = classic
    if rich:
        conds["mask_rich"] = rich
    if ssl:
        conds["ssl"] = ssl
    return conds


def _overlay(rgb: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int], alpha: float = 0.45):
    out = rgb.astype(np.float32).copy()
    m = mask > 0.5
    for c in range(3):
        out[..., c][m] = (1 - alpha) * out[..., c][m] + alpha * color[c]
    return np.clip(out, 0, 255).astype(np.uint8)


def _load_original_rgb(root_path: str, image_name: str) -> np.ndarray:
    """Raw CXR from disk (RGB uint8), not model-normalized tensor."""
    from PIL import Image

    path = Path(root_path) / "Images" / image_name.replace("mask_", "")
    return np.asarray(Image.open(path).convert("RGB"))


def _load_original_gt(root_path: str, image_name: str) -> np.ndarray:
    from PIL import Image

    path = Path(root_path) / "GTs" / image_name
    gt = np.asarray(Image.open(path))
    if gt.ndim == 3:
        gt = gt[..., 0]
    return (gt > 127).astype(np.float32)


def _resize_mask(mask: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    """Nearest-neighbor resize mask to (H, W)."""
    from PIL import Image

    h, w = hw
    im = Image.fromarray((mask > 0.5).astype(np.uint8) * 255)
    im = im.resize((w, h), Image.NEAREST)
    return (np.asarray(im) > 127).astype(np.float32)


def _rot90_cw(x: np.ndarray) -> np.ndarray:
    """Clockwise 90°."""
    return np.ascontiguousarray(np.rot90(x, k=-1))


def _pred_to_disk(mask: np.ndarray, disk_hw: Tuple[int, int]) -> np.ndarray:
    """Map model/MONAI mask (H↔W vs disk) onto disk CXR shape."""
    # Model spatial axes are transposed vs PIL disk; resize in model axes then .T.
    h, w = disk_hw
    m = _resize_mask(mask, (w, h))
    return np.ascontiguousarray(m.T)


def _render_pair_figure(
    *,
    fig_dir: Path,
    root_path: str,
    name: str,
    rank: int,
    improve: str,
    baseline: str,
    delta: float,
    dice_improve: float,
    dice_baseline: float,
    prompt_improve: str,
    prompt_baseline: str,
    pred_b: np.ndarray,
    pred_i: np.ndarray,
    plt,
    rotate_cw90: bool = False,
) -> Path:
    """Original upright CXR + overlays (preds mapped from model/MONAI axes).

    Disk QaTa CXRs are already head-up; old panels looked sideways because they
    showed the model tensor. Optional ``rotate_cw90`` is left for rare cases.
    """
    rgb = _load_original_rgb(root_path, name)
    gt = _load_original_gt(root_path, name)
    if gt.shape[:2] != rgb.shape[:2]:
        gt = _resize_mask(gt, rgb.shape[:2])
    pb = _pred_to_disk(pred_b, rgb.shape[:2])
    pi = _pred_to_disk(pred_i, rgb.shape[:2])
    if rotate_cw90:
        rgb, gt, pb, pi = map(_rot90_cw, (rgb, gt, pb, pi))

    panels = [
        ("Image", rgb),
        ("GT", _overlay(rgb, gt, (0, 255, 0))),
        (f"{baseline}\nDice {dice_baseline:.3f}", _overlay(rgb, pb, (255, 64, 64))),
        (f"{improve}\nDice {dice_improve:.3f} (Δ{delta:+.3f})", _overlay(rgb, pi, (64, 128, 255))),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, (title, im) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(
        f"{name}\n"
        f"base: {prompt_baseline[:90]}\n"
        f"impr: {prompt_improve[:90]}",
        fontsize=8,
        y=1.08,
    )
    fig.tight_layout()
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)[:80]
    fig_path = fig_dir / f"{improve}_vs_{baseline}_r{rank:02d}_{safe}.png"
    fig.savefig(fig_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return fig_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="./config/training.yaml")
    ap.add_argument("--ckpt", default="./save_model/base_pct100_best.ckpt")
    ap.add_argument(
        "--enriched-csv",
        default="./data/qata_prompt_enriched/test.csv",
    )
    ap.add_argument(
        "--ssl-csv",
        default="",
        help="Optional test SSL CSV (Image,Description)",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--out-dir",
        default="./outputs/samples/text_granularity",
    )
    ap.add_argument("--tag", default="", help="suffix for run folder name")
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument(
        "--pairs",
        default="location:no_text,full:nature_quantity,full:location,mask_classic:full,mask_rich:full",
        help="comma list of improve:baseline pairs for qualitative panels",
    )
    ap.add_argument(
        "--regen-figures",
        default="",
        help="Path to existing metrics.json: only redraw qualitative panels "
        "(original CXR overlays). Skips full test sweep.",
    )
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.chdir(root)

    import torch
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from transformers import AutoTokenizer

    import utils.config as config
    from agent_prompt.metrics import dice_binary, iou_binary, summarize_condition
    from engine.wrapper import LanGuideMedSegWrapper
    from utils.dataset import QaTa

    cfg = config.load_cfg_from_cfg_file(args.config)
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    tag = args.tag or Path(args.ckpt).stem.replace(".ckpt", "")
    out_dir = Path(args.out_dir) / tag
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    class _A:
        pass

    a = _A()
    a.bert_type = cfg.bert_type
    a.vision_type = cfg.vision_type
    a.project_dim = cfg.project_dim
    a.lr = cfg.lr

    print(f"Loading {args.ckpt} on {device}", flush=True)
    model = LanGuideMedSegWrapper(a)
    blob = torch.load(args.ckpt, map_location="cpu")
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(cfg.bert_type, trust_remote_code=True)

    ds = QaTa(
        csv_path=cfg.test_csv_path,
        root_path=cfg.test_root_path,
        tokenizer=cfg.bert_type,
        image_size=cfg.image_size,
        mode="test",
    )

    enriched = None
    if Path(args.enriched_csv).is_file():
        enriched = pd.read_csv(args.enriched_csv).set_index("Image", drop=False)

    ssl_map: Dict[str, str] = {}
    if args.ssl_csv and Path(args.ssl_csv).is_file():
        sdf = pd.read_csv(args.ssl_csv)
        ssl_map = {str(r["Image"]): str(r["Description"]) for _, r in sdf.iterrows()}

    n = len(ds) if not args.limit else min(args.limit, len(ds))
    print(f"Evaluating n={n}", flush=True)

    dices: Dict[str, List[float]] = defaultdict(list)
    ious: Dict[str, List[float]] = defaultdict(list)
    per_image: List[Dict[str, Any]] = []
    name_to_idx = {name: i for i, name in enumerate(ds.image_list)}

    def encode(prompt: str):
        tok = tokenizer.encode_plus(
            prompt,
            padding="max_length",
            max_length=24,
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return {
            "input_ids": tok["input_ids"].to(device),
            "attention_mask": tok["attention_mask"].to(device),
        }

    @torch.no_grad()
    def predict(image_t, prompt: str):
        pred = model([image_t.unsqueeze(0), encode(prompt)])
        return (pred.squeeze().detach().cpu().numpy() > 0.5).astype(np.float32)

    # Fast path: redraw panels from an existing metrics.json (no full sweep)
    if args.regen_figures:
        meta_path = Path(args.regen_figures)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        pair_reports = meta.get("pair_improvements") or {}
        # write into same folder as metrics.json
        fig_dir = meta_path.parent / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        n_fig = 0
        for key, report in pair_reports.items():
            if "_vs_" not in key:
                continue
            improve, baseline = key.split("_vs_", 1)
            for rank, item in enumerate(report.get("top") or [], start=1):
                name = item["image"]
                idx = name_to_idx.get(name)
                if idx is None:
                    print(f"[skip] not in test set: {name}", flush=True)
                    continue
                (image_t, _), _ = ds[idx]
                image_t = image_t.to(device)
                prompt_b = item.get("prompt_baseline") or ""
                prompt_i = item.get("prompt_improve") or ""
                pred_b = predict(image_t, prompt_b)
                pred_i = predict(image_t, prompt_i)
                path = _render_pair_figure(
                    fig_dir=fig_dir,
                    root_path=cfg.test_root_path,
                    name=name,
                    rank=rank,
                    improve=improve,
                    baseline=baseline,
                    delta=float(item.get("delta_dice", 0.0)),
                    dice_improve=float(item.get("dice_improve", 0.0)),
                    dice_baseline=float(item.get("dice_baseline", 0.0)),
                    prompt_improve=prompt_i,
                    prompt_baseline=prompt_b,
                    pred_b=pred_b,
                    pred_i=pred_i,
                    plt=plt,
                )
                n_fig += 1
                print(f"[fig] {path.name}", flush=True)
        print(f"Regenerated {n_fig} figures under {fig_dir} (original upright CXR)")
        return 0

    for idx in range(n):
        (image_t, _), gt_t = ds[idx]
        gt = (gt_t.numpy() > 0.5).astype(np.float32).squeeze()
        name = ds.image_list[idx]
        orig = ds.caption_list[idx]

        classic = rich = None
        if enriched is not None and name in enriched.index:
            row = enriched.loc[name]
            classic = str(row.get("Description_mask_classic", "") or "") or None
            rich = str(row.get("Description_mask_rich", "") or "") or None
        ssl = ssl_map.get(name)

        conds = _build_conditions(orig, classic=classic, rich=rich, ssl=ssl)
        image_t = image_t.to(device)
        dice_row: Dict[str, float] = {}
        iou_row: Dict[str, float] = {}
        # keep preds only for later top-k (memory); store None placeholder
        for cname, prompt in conds.items():
            pred = predict(image_t, prompt)
            d = float(dice_binary(pred, gt))
            iou = float(iou_binary(pred, gt))
            dices[cname].append(d)
            ious[cname].append(iou)
            dice_row[cname] = d
            iou_row[cname] = iou

        per_image.append(
            {
                "image": name,
                "prompts": conds,
                "dice": dice_row,
                "iou": iou_row,
            }
        )
        if (idx + 1) % 50 == 0 or idx + 1 == n:
            print(f"processed {idx+1}/{n}", flush=True)

    order = [
        "no_text",
        "nature",
        "quantity",
        "nature_quantity",
        "location",
        "full",
        "mask_classic",
        "mask_rich",
        "ssl",
    ]
    order = [k for k in order if k in dices]
    summary = {k: summarize_condition(k, dices[k], ious[k]).to_dict() for k in order}

    # Parse improve pairs
    pairs: List[Tuple[str, str]] = []
    for part in args.pairs.split(","):
        part = part.strip()
        if not part or ":" not in part:
            continue
        a_name, b_name = part.split(":", 1)
        if a_name in dices and b_name in dices:
            pairs.append((a_name, b_name))

    pair_reports = {}
    for improve, baseline in pairs:
        deltas = [
            (
                i,
                per_image[i]["dice"][improve] - per_image[i]["dice"][baseline],
                per_image[i],
            )
            for i in range(n)
        ]
        deltas.sort(key=lambda x: -x[1])
        top = deltas[: args.topk]
        mean_delta = float(np.mean([d for _, d, _ in deltas]))
        pair_reports[f"{improve}_vs_{baseline}"] = {
            "mean_delta_dice": mean_delta,
            "improve_mean": summary[improve]["dice_mean"],
            "baseline_mean": summary[baseline]["dice_mean"],
            "top": [
                {
                    "image": row["image"],
                    "delta_dice": float(delta),
                    "dice_improve": row["dice"][improve],
                    "dice_baseline": row["dice"][baseline],
                    "prompt_improve": row["prompts"][improve],
                    "prompt_baseline": row["prompts"][baseline],
                    "prompt_full": row["prompts"].get("full"),
                    "prompt_classic": row["prompts"].get("mask_classic"),
                    "prompt_rich": row["prompts"].get("mask_rich"),
                }
                for _, delta, row in top
                if delta > 0
            ],
        }

        # Render qualitative panels for top positive deltas (original upright CXR)
        for rank, (i, delta, row) in enumerate(top, start=1):
            if delta <= 0.02:
                continue
            (image_t, _), _ = ds[i]
            image_t = image_t.to(device)
            pred_b = predict(image_t, row["prompts"][baseline])
            pred_i = predict(image_t, row["prompts"][improve])
            _render_pair_figure(
                fig_dir=fig_dir,
                root_path=cfg.test_root_path,
                name=row["image"],
                rank=rank,
                improve=improve,
                baseline=baseline,
                delta=float(delta),
                dice_improve=float(row["dice"][improve]),
                dice_baseline=float(row["dice"][baseline]),
                prompt_improve=row["prompts"][improve],
                prompt_baseline=row["prompts"][baseline],
                pred_b=pred_b,
                pred_i=pred_i,
                plt=plt,
            )

    out = {
        "config": {
            "n": n,
            "ckpt": args.ckpt,
            "device": device,
            "enriched_csv": args.enriched_csv,
            "ssl_csv": args.ssl_csv or None,
            "note": (
                "Inference-only text swap on a frozen ckpt (not paper-style retrain). "
                "Dice/IoU are per-image means."
            ),
        },
        "summary": summary,
        "paper_table3_proxy": {
            k: summary[k]
            for k in (
                "no_text",
                "nature_quantity",
                "location",
                "full",
            )
            if k in summary
        },
        "pair_improvements": pair_reports,
    }
    out_json = out_dir / "metrics.json"
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # compact CSV of means
    rows = [
        {
            "condition": k,
            "dice": summary[k]["dice_mean"],
            "iou": summary[k]["iou_mean"],
            "n": summary[k]["n"],
        }
        for k in order
    ]
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)

    # save compact per-image dice for further analysis
    slim = []
    for row in per_image:
        item = {"image": row["image"]}
        item.update({f"dice_{k}": row["dice"][k] for k in order})
        slim.append(item)
    pd.DataFrame(slim).to_csv(out_dir / "per_image_dice.csv", index=False)

    print("=== Text granularity / enhancement (per-image Dice/IoU) ===")
    print(f"{'condition':<18} {'Dice':>7} {'IoU':>7} {'n':>6}")
    for k in order:
        v = summary[k]
        print(f"{k:<18} {v['dice_mean']:>7.3f} {v['iou_mean']:>7.3f} {v['n']:>6}")
    print(f"Wrote {out_json}")
    print(f"Figures under {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
