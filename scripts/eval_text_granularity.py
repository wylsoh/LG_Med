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


def _to_rgb(image_t) -> np.ndarray:
    """CHW torch/np [0,1] → HWC uint8."""
    x = image_t.detach().cpu().numpy() if hasattr(image_t, "detach") else np.asarray(image_t)
    if x.ndim == 3 and x.shape[0] in (1, 3):
        x = np.transpose(x, (1, 2, 0))
    if x.ndim == 2:
        x = np.stack([x, x, x], axis=-1)
    if x.shape[-1] == 1:
        x = np.repeat(x, 3, axis=-1)
    if x.max() <= 1.5:
        x = x * 255.0
    return np.clip(x, 0, 255).astype(np.uint8)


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

        # Render qualitative panels for top positive deltas
        for rank, (i, delta, row) in enumerate(top, start=1):
            if delta <= 0.02:
                continue
            (image_t, _), gt_t = ds[i]
            gt = (gt_t.numpy() > 0.5).astype(np.float32).squeeze()
            rgb = _to_rgb(image_t)
            image_t = image_t.to(device)
            pred_b = predict(image_t, row["prompts"][baseline])
            pred_i = predict(image_t, row["prompts"][improve])

            panels = [
                ("Image", rgb),
                ("GT", _overlay(rgb, gt, (0, 255, 0))),
                (
                    f"{baseline}\nDice {row['dice'][baseline]:.3f}",
                    _overlay(rgb, pred_b, (255, 64, 64)),
                ),
                (
                    f"{improve}\nDice {row['dice'][improve]:.3f} (Δ{delta:+.3f})",
                    _overlay(rgb, pred_i, (64, 128, 255)),
                ),
            ]
            fig, axes = plt.subplots(1, 4, figsize=(14, 4))
            for ax, (title, im) in zip(axes, panels):
                ax.imshow(im)
                ax.set_title(title, fontsize=9)
                ax.axis("off")
            fig.suptitle(
                f"{row['image']}\n"
                f"base: {row['prompts'][baseline][:90]}\n"
                f"impr: {row['prompts'][improve][:90]}",
                fontsize=8,
                y=1.08,
            )
            fig.tight_layout()
            safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", row["image"])[:80]
            fig_path = fig_dir / f"{improve}_vs_{baseline}_r{rank:02d}_{safe}.png"
            fig.savefig(fig_path, dpi=140, bbox_inches="tight")
            plt.close(fig)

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
