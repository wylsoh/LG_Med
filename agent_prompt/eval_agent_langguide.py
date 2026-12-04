#!/usr/bin/env python3
"""Real LanGuideMedSeg Dice for agent prompts on the server QaTa dataset.

Compares segmentation quality under different text conditions:
  empty_generic / bad_init / agent_draft / agent_refined / gt_text

Designed for AutoDL paths in config/training.yaml:
  ../autodl-tmp/data/QaTa-COV19-v2/...
  ./save_model/medseg.ckpt

Usage (on the GPU server)::

  cd /root/LG_Med
  python eval_agent_langguide.py --limit 64 --out agent_prompt/runs/eval_langguide_smoke.json
  python eval_agent_langguide.py --out agent_prompt/runs/eval_langguide_test.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from agent_prompt.features import VisualCues, extract_visual_cues, mask_zone_occupation
from agent_prompt.feedback import build_feedback, synthesize_pseudo_mask_from_cues
from agent_prompt.metrics import dice_binary, iou_binary, score_prompt, summarize_condition
from agent_prompt.prompt_agent import PromptAgent


BAD_INIT = "Unilateral pulmonary infection, one infected area, upper right lung."
EMPTY = "Unilateral pulmonary infection, one infected area, unspecified lung."


def _load_cfg(config_path: str):
    import utils.config as config

    return config.load_cfg_from_cfg_file(config_path)


def _load_model(args, ckpt: str, device: str):
    import torch
    from engine.wrapper import LanGuideMedSegWrapper

    model = LanGuideMedSegWrapper(args)
    blob = torch.load(ckpt, map_location="cpu")
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    model.load_state_dict(state, strict=True)
    model.eval()
    model.to(device)
    return model


def _encode_text(tokenizer, prompt: str, device: str):
    import torch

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


def _predict_mask(model, image_t, text_dict):
    import torch

    with torch.no_grad():
        pred = model([image_t.unsqueeze(0), text_dict])
        return (pred.squeeze().detach().cpu().numpy() > 0.5).astype(np.float32)


def _load_raw_image(path: str) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="./config/training.yaml")
    ap.add_argument("--ckpt", default="./save_model/medseg.ckpt")
    ap.add_argument("--limit", type=int, default=0, help="0 = all test samples")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", default="agent_prompt/runs/eval_langguide_test.json")
    ap.add_argument("--save-examples", type=int, default=8)
    args_cli = ap.parse_args()

    cfg = _load_cfg(args_cli.config)

    # resolve paths relative to repo root
    # Repo root (this file lives under agent_prompt/)
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)

    test_csv = cfg.test_csv_path
    test_root = cfg.test_root_path
    ckpt = args_cli.ckpt

    for label, p in (("test_csv", test_csv), ("test_root", test_root), ("ckpt", ckpt)):
        if not Path(p).exists():
            print(
                f"[missing] {label}={p}\n"
                "This script must run on the AutoDL / server machine that holds "
                "QaTa-COV19-v2 + medseg.ckpt. Cloud Agent VMs do not have these files.",
                file=sys.stderr,
            )
            return 2

    import torch
    from transformers import AutoTokenizer

    from utils.dataset import QaTa

    device = args_cli.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA unavailable → cpu", file=sys.stderr)
        device = "cpu"

    class _A:
        pass

    a = _A()
    a.bert_type = cfg.bert_type
    a.vision_type = cfg.vision_type
    a.project_dim = cfg.project_dim
    a.lr = cfg.lr

    print(f"Loading model from {ckpt} on {device}…", flush=True)
    model = _load_model(a, ckpt, device)
    tokenizer = AutoTokenizer.from_pretrained(cfg.bert_type, trust_remote_code=True)

    ds = QaTa(
        csv_path=test_csv,
        root_path=test_root,
        tokenizer=cfg.bert_type,
        image_size=cfg.image_size,
        mode="test",
    )
    n = len(ds) if not args_cli.limit else min(args_cli.limit, len(ds))
    print(f"Evaluating n={n} / {len(ds)} test samples", flush=True)

    agent = PromptAgent(backend="rule")

    dices: Dict[str, List[float]] = defaultdict(list)
    ious: Dict[str, List[float]] = defaultdict(list)
    prompt_scores = {"agent_draft": [], "agent_refined": []}
    examples = []

    for idx in range(n):
        (image_t, _text_gt), gt_t = ds[idx]
        gt = (gt_t.numpy() > 0.5).astype(np.float32).squeeze()
        gt_caption = ds.caption_list[idx]

        # raw image for coarse cues
        img_name = ds.image_list[idx].replace("mask_", "", 1)
        raw_path = os.path.join(ds.root_path, "Images", img_name)
        try:
            raw = _load_raw_image(raw_path)
        except Exception:
            raw = image_t.numpy().transpose(1, 2, 0)

        cues = extract_visual_cues(raw)
        draft = agent.draft(cues)

        # refine against zones occupied by GT mask (oracle geometry feedback)
        occupied, n_comp, lat = mask_zone_occupation(gt)
        zone_keys = list(cues.zone_scores.keys())
        gt_cues = VisualCues(
            active_zones=occupied or cues.active_zones,
            zone_scores={z: 1.0 if z in occupied else 0.05 for z in zone_keys},
            n_hotspots=max(1, n_comp),
            laterality=lat if lat != "uncertain" else cues.laterality,
            intensity_mean=cues.intensity_mean,
            notes=["from_gt_mask"],
        )
        oracle_mask = synthesize_pseudo_mask_from_cues(gt_cues)
        fb = build_feedback(draft, cues, mask=oracle_mask)
        refined = agent.refine(draft, fb, cues)
        fb2 = build_feedback(refined, cues, mask=oracle_mask)
        if not fb2.get("ok"):
            refined = agent.refine(refined, fb2, cues)

        conds = {
            "empty_generic": EMPTY,
            "bad_init": BAD_INIT,
            "agent_draft": draft.raw,
            "agent_refined": refined.raw,
            "gt_text": gt_caption,
        }

        image_t = image_t.to(device)
        for cname, prompt in conds.items():
            text = _encode_text(tokenizer, prompt, device)
            pred = _predict_mask(model, image_t, text)
            dices[cname].append(dice_binary(pred, gt))
            ious[cname].append(iou_binary(pred, gt))

        prompt_scores["agent_draft"].append(score_prompt(draft.raw, gt_caption))
        prompt_scores["agent_refined"].append(score_prompt(refined.raw, gt_caption))

        if len(examples) < args_cli.save_examples:
            examples.append(
                {
                    "image": ds.image_list[idx],
                    "gt": gt_caption,
                    "draft": draft.raw,
                    "refined": refined.raw,
                    "dice": {k: dices[k][-1] for k in conds},
                }
            )

        if (idx + 1) % 50 == 0 or idx + 1 == n:
            print(f"processed {idx+1}/{n}", flush=True)

    from agent_prompt.metrics import aggregate_prompt_scores

    order = ["empty_generic", "bad_init", "agent_draft", "agent_refined", "gt_text"]
    seg_summary = {
        k: summarize_condition(k, dices[k], ious[k]).to_dict() for k in order if k in dices
    }
    out = {
        "config": {
            "csv": test_csv,
            "root": test_root,
            "ckpt": ckpt,
            "n": n,
            "device": device,
            "note": "Real LanGuideMedSeg Dice/IoU under different text prompts.",
        },
        "prompt_accuracy": {
            k: aggregate_prompt_scores(v) for k, v in prompt_scores.items()
        },
        "langguide_segmentation": seg_summary,
        "examples": examples,
    }

    out_path = Path(args_cli.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== LanGuide Dice / IoU ===")
    print(f"{'condition':<16} {'Dice':>7} {'IoU':>7} {'n':>6}")
    for k, v in seg_summary.items():
        print(f"{k:<16} {v['dice_mean']:>7.3f} {v['iou_mean']:>7.3f} {v['n']:>6}")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
