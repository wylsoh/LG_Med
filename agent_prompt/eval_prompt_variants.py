#!/usr/bin/env python3
"""Compare LanGuide Dice under original / classic / rich / sized prompts.

Does not retrain — only swaps the text condition at inference to see whether
geometry-accurate / richer / sized prompts already help the current ckpt.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="./config/training.yaml")
    ap.add_argument("--ckpt", default="./save_model/medseg.ckpt")
    ap.add_argument(
        "--enriched-csv",
        default="./data/qata_prompt_enriched/test.csv",
        help="CSV from scripts/generate_training_prompts.py",
    )
    ap.add_argument("--limit", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="agent_prompt/runs/eval_prompt_variants_smoke.json")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer

    import utils.config as config
    from agent_prompt.metrics import dice_binary, iou_binary, summarize_condition
    from agent_prompt.rich_prompts import prompts_from_mask
    from engine.wrapper import LanGuideMedSegWrapper
    from utils.dataset import QaTa

    cfg = config.load_cfg_from_cfg_file(args.config)
    # Repo root (this file lives under agent_prompt/)
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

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
        enriched = pd.read_csv(args.enriched_csv)
        enriched = enriched.set_index("Image", drop=False)

    n = len(ds) if not args.limit else min(args.limit, len(ds))
    print(f"Evaluating n={n}", flush=True)

    dices: Dict[str, List[float]] = defaultdict(list)
    ious: Dict[str, List[float]] = defaultdict(list)
    examples = []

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

    from PIL import Image

    for idx in range(n):
        (image_t, _), gt_t = ds[idx]
        gt = (gt_t.numpy() > 0.5).astype(np.float32).squeeze()

        name = ds.image_list[idx]
        orig = ds.caption_list[idx]

        # Prompts are anatomical (upright PIL GT), same convention as QaTa CSV.
        gt_path = os.path.join(ds.root_path, "GTs", name)
        mask_pil = np.asarray(Image.open(gt_path).convert("L"))
        bundle = prompts_from_mask(mask_pil)
        classic = bundle.classic
        rich = bundle.rich
        sized = bundle.sized
        if enriched is not None and name in enriched.index:
            row = enriched.loc[name]
            classic = str(row.get("Description_mask_classic", classic))
            rich = str(row.get("Description_mask_rich", rich))
            sized = str(row.get("Description_mask_sized", sized))

        image_t = image_t.to(device)
        conds = {
            "gt_original": orig,
            "mask_classic": classic,
            "mask_rich": rich,
            "mask_sized": sized,
        }
        for cname, prompt in conds.items():
            pred = predict(image_t, prompt)
            dices[cname].append(dice_binary(pred, gt))
            ious[cname].append(iou_binary(pred, gt))

        if len(examples) < 8:
            examples.append(
                {
                    "image": name,
                    "prompts": conds,
                    "dice": {k: dices[k][-1] for k in conds},
                    "extent": bundle.extent,
                    "zones": bundle.zones,
                    "size_ok": bundle.size_ok,
                    "size_phrase": bundle.size_phrase,
                    "size_reason": bundle.size_reason,
                }
            )
        if (idx + 1) % 20 == 0 or idx + 1 == n:
            print(f"processed {idx+1}/{n}", flush=True)

    order = ["gt_original", "mask_classic", "mask_rich", "mask_sized"]
    summary = {k: summarize_condition(k, dices[k], ious[k]).to_dict() for k in order}
    out = {
        "config": {
            "n": n,
            "ckpt": args.ckpt,
            "device": device,
            "note": "Inference-only prompt swap; not a retrained model.",
        },
        "langguide_segmentation": summary,
        "examples": examples,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Prompt variant Dice / IoU ===")
    print(f"{'condition':<16} {'Dice':>7} {'IoU':>7} {'n':>6}")
    for k, v in summary.items():
        print(f"{k:<16} {v['dice_mean']:>7.3f} {v['iou_mean']:>7.3f} {v['n']:>6}")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
