"""Zero-training feasibility probe for text-free language-guided segmentation.

Question: of the text->Dice gain on QaTa, how much is information that is already
present in the image (hence unreachable by any image-derived pseudo-text module)?

Probes (all forward-only, no training):
  P1. Text content ablation on valid: full / location / nature+quantity / empty.
  P2. Oracle location text derived from GT mask  -> upper bound of any
      "derive location from the image" method.
  P3. Self-guidance: derive location from the model's OWN prediction (empty-text
      pass), then re-run. Zero training, tests whether the gain is just "re-read
      your own mask".

Orientation for P2 is chosen empirically (identity vs transpose) by maximizing
agreement with the caption's own location words.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import utils.config as config
from engine.wrapper import LanGuideMedSegWrapper
from utils.dataset import QaTa

ZONES = ["upper", "middle", "lower"]
SIDES = ["left", "right"]


def caption_to_bits(cap: str) -> np.ndarray:
    """Parse a location caption into 6 bits [upper_l, upper_r, mid_l, mid_r, low_l, low_r]."""
    c = cap.lower()
    bits = np.zeros(6, dtype=np.float32)
    # split into per-side segments
    for side in SIDES:
        # find segment mentioning this side
        for seg in re.split(r"and|,", c):
            if side not in seg:
                continue
            levels = []
            if "upper" in seg:
                levels.append("upper")
            if "middle" in seg or "mid " in seg or seg.strip().startswith("mid"):
                levels.append("middle")
            if "lower" in seg:
                levels.append("lower")
            if "all" in seg:
                levels = list(ZONES)
            for lv in levels:
                bits[ZONES.index(lv) * 2 + SIDES.index(side)] = 1.0
    return bits


def mask_to_bits(m: np.ndarray, thr: float = 0.5, transpose: bool = False,
                 area_frac: float = 0.01) -> np.ndarray:
    """6-bit zone occupancy of a binary mask. m: [H, W]."""
    b = (m > thr).astype(np.float32)
    if transpose:
        b = b.T
    H, W = b.shape
    bits = np.zeros(6, dtype=np.float32)
    for zi in range(3):
        rows = b[int(H * zi / 3): int(H * (zi + 1) / 3), :]
        zone_area = max(rows.shape[0] * rows.shape[1], 1)
        for si in range(2):
            cols = rows[:, int(W * si / 2): int(W * (si + 1) / 2)]
            if cols.sum() / zone_area > area_frac:
                bits[zi * 2 + si] = 1.0
    return bits


def bits_to_caption(bits: np.ndarray) -> str:
    parts = []
    for side in SIDES:
        levels = [ZONES[zi] for zi in range(3) if bits[zi * 2 + SIDES.index(side)] > 0]
        if not levels:
            continue
        if len(levels) == 3:
            parts.append(f"all {side} lung")
        else:
            parts.append(" and ".join(f"{lv} {side} lung" for lv in levels))
    if not parts:
        return "no infected area."
    return " and ".join(parts) + "."


@torch.no_grad()
def run_pass(model, dl, device, text_mode: str, caption_fn=None):
    """text_mode: 'empty' | 'gt' | 'fn' (caption_fn(batch_index, preds) -> list[str])"""
    tp = fp = fn = 0.0
    per_img = []
    n = 0
    for x, y in dl:
        image, text = x
        image = image.to(device)
        y = y.to(device)
        if text_mode == "empty":
            text = {k: torch.zeros_like(v) for k, v in text.items()}
            text["input_ids"][:, 0] = 101
        text = {k: v.to(device) for k, v in text.items()}
        preds = model([image, text])
        if isinstance(preds, (tuple, list)):
            preds = preds[0]
        pb = (preds > 0.5).float()
        yb = (y > 0.5).float()
        t = (pb * yb).sum(dim=(1, 2, 3))
        p = (pb * (1 - yb)).sum(dim=(1, 2, 3))
        f = ((1 - pb) * yb).sum(dim=(1, 2, 3))
        tp += t.sum().item()
        fp += p.sum().item()
        fn += f.sum().item()
        per_img.extend(((2 * t + 1e-6) / (2 * t + p + f + 1e-6)).cpu().tolist())
        n += image.size(0)
    return {
        "micro_dice": round(2 * tp / max(2 * tp + fp + fn, 1e-6), 5),
        "mean_dice": round(float(np.mean(per_img)), 5),
        "n": n,
    }


@torch.no_grad()
def pass_with_derived_text(model, dl, device, derive_from="gt", transpose=False,
                           thr=0.5, area_frac=0.01):
    """Two-stage: first get a mask (GT or model's own empty-text pred), derive 6-bit,
    build a location caption, then run a second forward with that caption."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("./lib/BiomedVLP-CXR-BERT-specialized",
                                        trust_remote_code=True)
    tp = fp = fn = 0.0
    per_img = []
    n = 0
    bits_all = []
    for x, y in dl:
        image, text = x
        image = image.to(device)
        y = y.to(device)

        if derive_from == "gt":
            src = y[:, 0].detach().cpu().numpy()
        else:
            text0 = {k: torch.zeros_like(v) for k, v in text.items()}
            text0["input_ids"][:, 0] = 101
            text0 = {k: v.to(device) for k, v in text0.items()}
            p0 = model([image, text0])
            if isinstance(p0, (tuple, list)):
                p0 = p0[0]
            src = p0[:, 0].detach().cpu().numpy()

        caps = []
        for i in range(src.shape[0]):
            bits = mask_to_bits(src[i], thr=thr, transpose=transpose, area_frac=area_frac)
            bits_all.append(bits)
            caps.append(bits_to_caption(bits))

        enc = tok(caps, padding="max_length", truncation=True, max_length=24,
                  return_tensors="pt")
        text2 = {k: v.to(device) for k, v in enc.items()}
        preds = model([image, text2])
        if isinstance(preds, (tuple, list)):
            preds = preds[0]

        pb = (preds > 0.5).float()
        yb = (y > 0.5).float()
        t = (pb * yb).sum(dim=(1, 2, 3))
        p = (pb * (1 - yb)).sum(dim=(1, 2, 3))
        f = ((1 - pb) * yb).sum(dim=(1, 2, 3))
        tp += t.sum().item()
        fp += p.sum().item()
        fn += f.sum().item()
        per_img.extend(((2 * t + 1e-6) / (2 * t + p + f + 1e-6)).cpu().tolist())
        n += image.size(0)

    return {
        "micro_dice": round(2 * tp / max(2 * tp + fp + fn, 1e-6), 5),
        "mean_dice": round(float(np.mean(per_img)), 5),
        "n": n,
        "bits": np.stack(bits_all) if bits_all else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="./config/training.yaml")
    ap.add_argument("--ckpt", default="./save_model/official_full.ckpt")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--out", default="./experiments/textfree_feasibility.json")
    args = ap.parse_args()

    cfg = config.load_cfg_from_cfg_file(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LanGuideMedSegWrapper(cfg)
    blob = torch.load(args.ckpt, map_location="cpu")
    sd = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    model.load_state_dict(sd, strict=False)
    model = model.to(device).eval()

    df = pd.read_csv(cfg.train_csv_path)
    caps = list(df["Description"].fillna("").astype(str))
    cut = int(0.8 * len(caps))
    valid_caps = caps[cut:]

    results = {}

    def build_dl(csv_path, mode="valid"):
        ds = QaTa(csv_path=csv_path, root_path=cfg.train_root_path if mode == "valid" else cfg.test_root_path,
                  tokenizer=cfg.bert_type, image_size=cfg.image_size, mode=mode)
        return ds, DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # ---------- P1: text content ablation ----------
    print("\n=== P1: text content ablation (valid) ===", flush=True)
    for name, csv in [
        ("full", cfg.train_csv_path),
        ("location", "./data/prompt_gran/train_location.csv"),
        ("nature_quantity", "./data/prompt_gran/train_nature_quantity.csv"),
        ("no_text", "./data/prompt_gran/train_no_text.csv"),
    ]:
        _, dl = build_dl(csv)
        r = run_pass(model, dl, device, "gt")
        results[f"P1_{name}"] = r
        print(f"  {name:16s} micro={r['micro_dice']:.5f} mean={r['mean_dice']:.5f}", flush=True)

    # ---------- P2: orientation check + oracle location from GT mask ----------
    print("\n=== P2: oracle location text from GT mask ===", flush=True)
    _, dl = build_dl(cfg.train_csv_path)
    # orientation agreement check on first 200 samples
    agree = {}
    for tr in (False, True):
        tot = hit = 0
        for i, (x, y) in enumerate(dl):
            if i >= 7:
                break
            gts = y[:, 0].numpy()
            for j in range(gts.shape[0]):
                idx = i * args.batch_size + j
                if idx >= len(valid_caps):
                    break
                cb = caption_to_bits(valid_caps[idx])
                mb = mask_to_bits(gts[j], transpose=tr)
                tot += 6
                hit += int((cb == mb).sum())
        agree[tr] = hit / max(tot, 1)
        print(f"  transpose={tr}: caption/mask bit agreement = {agree[tr]:.4f}", flush=True)
    best_tr = max(agree, key=agree.get)
    print(f"  -> using transpose={best_tr}", flush=True)

    for tr in (False, True):
        r = pass_with_derived_text(model, dl, device, derive_from="gt", transpose=tr)
        r.pop("bits", None)
        results[f"P2_oracle_gt_mask_tr{int(tr)}"] = r
        print(f"  GT-mask derived text (tr={tr}): micro={r['micro_dice']:.5f} "
              f"mean={r['mean_dice']:.5f}", flush=True)

    # ---------- P3: self-guidance from own prediction ----------
    print("\n=== P3: self-guidance from model's own prediction ===", flush=True)
    r = pass_with_derived_text(model, dl, device, derive_from="pred", transpose=best_tr)
    r.pop("bits", None)
    results["P3_self_from_pred"] = r
    print(f"  self-derived text: micro={r['micro_dice']:.5f} mean={r['mean_dice']:.5f}",
          flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n[probe] saved -> {out}")

    # ---------- summary ----------
    print("\n" + "=" * 66)
    print("TEXT-FREE FEASIBILITY SUMMARY (valid, official_full)")
    print("=" * 66)
    base = results["P1_no_text"]["micro_dice"]
    for k, v in results.items():
        print(f"{k:28s} micro={v['micro_dice']:.5f}  Δ={100*(v['micro_dice']-base):+.2f}pp")
    print("=" * 66)


if __name__ == "__main__":
    main()
