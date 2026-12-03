#!/usr/bin/env python3
"""Verify that QaTa's three prompt slots have different spatial precision.

Frozen ckpt (trained on full three-slot text). For each test image, swap only
the text and measure per-image Dice. No retrain needed.

Conditions
----------
Ladder (presence):
  none | S1 | S2 | S1+S2 | S3 | S1+S3 | S2+S3 | full

Perturbations (wrong info, same syntax):
  shuffle_S1 / shuffle_S2 / shuffle_S3  — replace that slot with another
  sample's value (seeded)

Pass criteria (printed as VERDICT)
----------------------------------
  1. mean(S3) >= mean(S1+S2) + margin
  2. mean(S3) ≈ mean(full)   (|Δ| <= loc_full_tol)
  3. Δ(full - shuffle_S3) >= Δ(full - shuffle_S2)
     and Δ(full - shuffle_S3) >= Δ(full - shuffle_S1)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def _split(text: str) -> Tuple[str, str, str]:
    from agent_prompt.prompt_agent import parse_prompt

    d = parse_prompt(text)
    return d.nature, d.quantity, d.location.rstrip(".")


def _compose(nature: str, quantity: str, location: str) -> str:
    from agent_prompt.prompt_agent import compose_prompt

    return compose_prompt(nature, quantity, location)


def _build_ladder(nature: str, quantity: str, location: str, full: str) -> Dict[str, str]:
    return {
        "none": "",
        "S1": f"{nature}.",
        "S2": f"{quantity}.",
        "S1+S2": f"{nature}, {quantity}.",
        "S3": f"{location}.",
        "S1+S3": f"{nature}, {location}.",
        "S2+S3": f"{quantity}, {location}.",
        "full": full if full.endswith(".") else f"{full}.",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config",
        default="./config/training_gran_full.yaml",
        help="yaml providing bert_type / paths / image_size",
    )
    ap.add_argument(
        "--ckpt",
        default="./save_model/gran_full_best.ckpt",
        help="ckpt trained with full three-slot prompts",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--out-dir",
        default="./outputs/samples/slot_precision",
    )
    ap.add_argument("--margin", type=float, default=0.01, help="S3 - (S1+S2) Dice margin")
    ap.add_argument(
        "--loc-full-tol",
        type=float,
        default=0.01,
        help="|S3 - full| Dice tolerance",
    )
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.chdir(root)

    import torch
    from transformers import AutoTokenizer

    import utils.config as config
    from agent_prompt.metrics import dice_binary, iou_binary, summarize_condition
    from engine.wrapper import LanGuideMedSegWrapper
    from utils.dataset import QaTa

    cfg = config.load_cfg_from_cfg_file(args.config)
    # Prefer original full prompts for slot parsing
    test_csv = getattr(cfg, "test_csv_path", None)
    # If gran_full csv, still fine (same text). Fall back to dataset prompt csv.
    if not test_csv or not Path(str(test_csv)).is_file():
        test_csv = "../autodl-tmp/data/QaTa-COV19-v2/prompt/test.csv"

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    tag = Path(args.ckpt).stem.replace(".ckpt", "")
    out_dir = Path(args.out_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    class _A:
        pass

    a = _A()
    a.bert_type = cfg.bert_type
    a.vision_type = cfg.vision_type
    a.project_dim = cfg.project_dim
    a.lr = getattr(cfg, "lr", 3e-4)

    print(f"[slot_precision] ckpt={args.ckpt} device={device}", flush=True)
    model = LanGuideMedSegWrapper(a)
    blob = torch.load(args.ckpt, map_location="cpu")
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(cfg.bert_type, trust_remote_code=True)

    ds = QaTa(
        csv_path=str(test_csv) if "prompt/test" in str(test_csv) else cfg.test_csv_path,
        root_path=cfg.test_root_path,
        tokenizer=cfg.bert_type,
        image_size=cfg.image_size,
        mode="test",
    )
    # If gran csv path was used but we want original — ds already has captions.
    n = len(ds) if not args.limit else min(args.limit, len(ds))

    # Pre-parse all slots for shuffle pool
    slots = [_split(ds.caption_list[i]) for i in range(len(ds))]
    rng = np.random.RandomState(args.seed)
    shuffle_idx = {
        "S1": rng.randint(0, len(ds), size=len(ds)),
        "S2": rng.randint(0, len(ds), size=len(ds)),
        "S3": rng.randint(0, len(ds), size=len(ds)),
    }
    # ensure not identity when possible
    for key in shuffle_idx:
        for i in range(len(ds)):
            if shuffle_idx[key][i] == i and len(ds) > 1:
                shuffle_idx[key][i] = (i + 1) % len(ds)

    order = [
        "none",
        "S1",
        "S2",
        "S1+S2",
        "S3",
        "S1+S3",
        "S2+S3",
        "full",
        "shuffle_S1",
        "shuffle_S2",
        "shuffle_S3",
    ]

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

    dices: Dict[str, List[float]] = defaultdict(list)
    ious: Dict[str, List[float]] = defaultdict(list)
    per_image = []

    print(f"[slot_precision] evaluating n={n}", flush=True)
    for idx in range(n):
        (image_t, _), gt_t = ds[idx]
        gt = (gt_t.numpy() > 0.5).astype(np.float32).squeeze()
        name = ds.image_list[idx]
        full = ds.caption_list[idx]
        nature, quantity, location = slots[idx]
        conds = _build_ladder(nature, quantity, location, full)

        j1, j2, j3 = shuffle_idx["S1"][idx], shuffle_idx["S2"][idx], shuffle_idx["S3"][idx]
        conds["shuffle_S1"] = _compose(slots[j1][0], quantity, location)
        conds["shuffle_S2"] = _compose(nature, slots[j2][1], location)
        conds["shuffle_S3"] = _compose(nature, quantity, slots[j3][2])

        image_t = image_t.to(device)
        dice_row, iou_row = {}, {}
        for cname in order:
            pred = predict(image_t, conds[cname])
            d = float(dice_binary(pred, gt))
            iou = float(iou_binary(pred, gt))
            dices[cname].append(d)
            ious[cname].append(iou)
            dice_row[cname] = d
            iou_row[cname] = iou

        per_image.append(
            {"image": name, "prompts": conds, "dice": dice_row, "iou": iou_row}
        )
        if (idx + 1) % 50 == 0 or idx + 1 == n:
            print(f"  processed {idx+1}/{n}", flush=True)

    summary = {k: summarize_condition(k, dices[k], ious[k]).to_dict() for k in order}
    mean = {k: float(summary[k]["dice_mean"]) for k in order}

    # Verdict
    c1 = mean["S3"] >= mean["S1+S2"] + args.margin
    c2 = abs(mean["S3"] - mean["full"]) <= args.loc_full_tol
    d_s1 = mean["full"] - mean["shuffle_S1"]
    d_s2 = mean["full"] - mean["shuffle_S2"]
    d_s3 = mean["full"] - mean["shuffle_S3"]
    c3 = (d_s3 >= d_s1 - 1e-9) and (d_s3 >= d_s2 - 1e-9)
    # soft ladder: none <= S1 or S2, S1+S2 <= S3
    c4 = mean["none"] <= min(mean["S1"], mean["S2"]) + 0.005
    c5 = mean["S1+S2"] <= mean["S3"] + 1e-9
    passed = bool(c1 and c2 and c3 and c5)

    verdict = {
        "passed": passed,
        "checks": {
            "S3_beats_S1S2": {"ok": c1, "S3": mean["S3"], "S1+S2": mean["S1+S2"], "margin": args.margin},
            "S3_near_full": {"ok": c2, "S3": mean["S3"], "full": mean["full"], "tol": args.loc_full_tol},
            "shuffle_S3_hurts_most": {
                "ok": c3,
                "delta_shuffle_S1": d_s1,
                "delta_shuffle_S2": d_s2,
                "delta_shuffle_S3": d_s3,
            },
            "none_le_single": {"ok": c4, "none": mean["none"], "S1": mean["S1"], "S2": mean["S2"]},
            "ladder_S1S2_le_S3": {"ok": c5, "S1+S2": mean["S1+S2"], "S3": mean["S3"]},
        },
        "claim": (
            "Three QaTa slots form a coarse→fine spatial precision ladder; "
            "finest slot (S3 location) dominates segmentation."
        ),
    }

    out = {
        "config": {
            "n": n,
            "ckpt": args.ckpt,
            "config_yaml": args.config,
            "test_csv": str(getattr(ds, "csv_path", test_csv)),
            "device": device,
            "seed": args.seed,
            "protocol": "frozen_ckpt_text_swap",
        },
        "summary": summary,
        "dice_means": mean,
        "verdict": verdict,
    }
    out_json = out_dir / "metrics.json"
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = [
        {"condition": k, "dice": mean[k], "iou": summary[k]["iou_mean"], "n": summary[k]["n"]}
        for k in order
    ]
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)

    slim = [{"image": r["image"], **{f"dice_{k}": r["dice"][k] for k in order}} for r in per_image]
    pd.DataFrame(slim).to_csv(out_dir / "per_image_dice.csv", index=False)

    print("=== Slot precision (frozen, per-image Dice) ===")
    print(f"{'condition':<12} {'Dice':>7}")
    for k in order:
        print(f"{k:<12} {mean[k]:>7.4f}")
    print("--- deltas vs full ---")
    for k in ("shuffle_S1", "shuffle_S2", "shuffle_S3", "none", "S1", "S2", "S1+S2", "S3"):
        print(f"  full - {k:<11} = {mean['full'] - mean[k]:+.4f}")
    print(f"VERDICT: {'PASS' if passed else 'FAIL'}  (details in {out_json})")
    for name, chk in verdict["checks"].items():
        print(f"  [{'OK' if chk['ok'] else 'NO'}] {name}: {chk}")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
