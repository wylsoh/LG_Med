#!/usr/bin/env python3
"""Visualize coarse→fine stage masks for hier_pyramid (or any stage-returning ckpt).

Recommended cases to inspect (easier to see refinement):
  1) Focal unilateral small lesion — coarse blob → fine boundary
  2) Bilateral multi-zone — mid stages should split left/right areas
  3) Extensive consolidation — coarse almost fills lung; fine trims edges
  4) Failure / hard cases — tiny satellite lesions that only appear at fine scales

Example::

  python scripts/viz_coarse_to_fine.py \\
    --ckpt save_model/hierpyr_best.ckpt \\
    --config config/training_hier_pyramid.yaml \\
    --images mask_sub-S08433_ses-E16090_run-1_bp-chest_vp-ap_dx.png \\
             mask_sub-S08047_ses-E16280_run-1_bp-chest_vp-ap_dx.png \\
    --out outputs/samples/coarse_to_fine
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _load_gray(path: Path, size=224) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0


def _overlay(img, mask, color=(1.0, 0.2, 0.15), alpha=0.45):
    rgb = np.stack([img] * 3, axis=-1)
    m = (mask > 0.5).astype(np.float32)[..., None]
    c = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    return np.clip(rgb * (1 - alpha * m) + c * alpha * m, 0, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="./config/training_hier_pyramid.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images", nargs="+", required=True, help="QaTa Test image filenames")
    ap.add_argument("--out", default="./outputs/samples/coarse_to_fine")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    import sys

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import utils.config as config
    from engine.wrapper import LanGuideMedSegWrapper
    from transformers import AutoTokenizer

    cfg = config.load_cfg_from_cfg_file(args.config)
    device = args.device if torch.cuda.is_available() or not str(args.device).startswith("cuda") else "cpu"

    class A:
        pass

    a = A()
    for k in (
        "bert_type",
        "vision_type",
        "project_dim",
        "lr",
        "model_variant",
        "text_slots",
        "hier_loc_mix",
        "deep_sup_weights",
        "cosine_loss_weight",
        "log_val_images",
        "val_vis_num",
    ):
        setattr(a, k, getattr(cfg, k, None))
    a.model_variant = getattr(cfg, "model_variant", "hier_pyramid")
    a.text_slots = True
    a.log_val_images = False
    a.lr = getattr(cfg, "lr", 3e-4)

    model = LanGuideMedSegWrapper(a)
    blob = torch.load(args.ckpt, map_location="cpu")
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    model.load_state_dict(state, strict=False)
    model.eval().to(device)
    tok = AutoTokenizer.from_pretrained(cfg.bert_type, trust_remote_code=True)

    import pandas as pd
    from utils.text_slots import slot_prompts

    csv = pd.read_csv(cfg.test_csv_path).set_index("Image", drop=False)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def encode(s: str):
        o = tok(
            s,
            padding="max_length",
            max_length=24,
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": o["input_ids"].to(device),
            "attention_mask": o["attention_mask"].to(device),
        }

    for name in args.images:
        row = csv.loc[name]
        caption = str(row["Description"])
        slots = slot_prompts(caption)
        text = {
            "full": encode(slots["full"]),
            "nature": encode(slots["nature"]),
            "quantity": encode(slots["quantity"]),
            "location": encode(slots["location"]),
        }
        img_path = Path(cfg.test_root_path) / "Images" / name
        gt_path = Path(cfg.test_root_path) / "GTs" / name
        img = _load_gray(img_path)
        gt = _load_gray(gt_path)
        # MONAI training uses transposed tensors; model expects that convention via dataset.
        # Match QaTa dataset: LoadImage then model sees transposed relative to PIL.
        img_t = torch.from_numpy(img.T[None, None]).float().to(device)
        with torch.no_grad():
            out = model([img_t, text])
        if isinstance(out, (tuple, list)):
            final, stages = out
        else:
            final, stages = out, {"pred_final": out}
        # upright for display (transpose back)
        def to_up(t):
            arr = t.squeeze().detach().cpu().numpy()
            if arr.ndim == 2:
                return arr.T
            return arr

        panels = [("input", img), ("gt", gt > 0.5)]
        colors = {
            "pred16": (1.0, 0.55, 0.1),
            "pred8": (1.0, 0.35, 0.1),
            "pred4": (1.0, 0.2, 0.15),
            "pred_final": (1.0, 0.15, 0.15),
        }
        for key in ("pred16", "pred8", "pred4", "pred_final"):
            if key not in stages and key != "pred_final":
                continue
            p = stages.get(key, final)
            p_up = F.interpolate(
                p.float(), size=(224, 224), mode="bilinear", align_corners=False
            )
            mask = to_up(p_up)
            panels.append((key, mask))

        # stitch row
        cells = []
        for title, arr in panels:
            if title == "input":
                vis = np.stack([arr] * 3, axis=-1)
            elif title == "gt":
                vis = _overlay(img, arr.astype(np.float32), color=(0.1, 0.9, 0.1))
            else:
                vis = _overlay(img, arr, color=colors.get(title, (1, 0, 0)))
            cells.append((title, vis))

        H = 224
        pad = 4
        W = len(cells) * (H + pad) - pad
        canvas = np.ones((H + 28, W, 3), dtype=np.float32)
        x0 = 0
        from PIL import ImageDraw, ImageFont

        for title, vis in cells:
            canvas[28 : 28 + H, x0 : x0 + H] = vis
            x0 += H + pad
        im = Image.fromarray((canvas * 255).astype(np.uint8))
        draw = ImageDraw.Draw(im)
        x0 = 0
        for title, _ in cells:
            draw.text((x0 + 4, 4), title, fill=(0, 0, 0))
            x0 += H + pad
        out_path = out_dir / f"{Path(name).stem}_coarse_to_fine.png"
        im.save(out_path)
        print("wrote", out_path, "| prompt:", caption[:80])

    print(
        "\nTip: prefer focal unilateral + bilateral multi-area + extensive cases side by side."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
