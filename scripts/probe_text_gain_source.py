"""Decisive probe: is the text gain semantic (location) or format-driven?

Feed official_full (trained on full captions) the SAME full-caption format but
with the location clause replaced by a WRONG location. If Dice stays high, the
model is not reading location semantics at all -> any pseudo-text module that
only conveys location cannot help.
"""
from __future__ import annotations

import json
import random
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

LOC_PAT = re.compile(r"((?:all |upper |middle |lower |upper middle |middle lower )*"
                     r"(?:left|right) lung(?: and (?:all |upper |middle |lower )*"
                     r"(?:left|right) lung)*)\.?\s*$", re.I)


@torch.no_grad()
def evaluate(model, dl, device, caps_override=None):
    tp = fp = fn = 0.0
    per_img = []
    from transformers import AutoTokenizer
    tok = None
    if caps_override is not None:
        tok = AutoTokenizer.from_pretrained("./lib/BioMedVLP-CXR-BERT-specialized".replace("BioMedVLP", "BiomedVLP"),
                                            trust_remote_code=True)
        pos = 0
    for x, y in dl:
        image, text = x
        image = image.to(device)
        y = y.to(device)
        if caps_override is not None:
            bs = image.size(0)
            caps = caps_override[pos: pos + bs]
            pos += bs
            enc = tok(caps, padding="max_length", truncation=True, max_length=24,
                      return_tensors="pt")
            text = {k: v.to(device) for k, v in enc.items()}
        else:
            text = {k: v.to(device) for k, v in text.items()}
        preds = model([image, text])
        if isinstance(preds, (tuple, list)):
            preds = preds[0]
        pb = (preds > 0.5).float()
        yb = (y > 0.5).float()
        t = (pb * yb).sum(dim=(1, 2, 3))
        p = (pb * (1 - yb)).sum(dim=(1, 2, 3))
        f = ((1 - pb) * yb).sum(dim=(1, 2, 3))
        tp += t.sum().item(); fp += p.sum().item(); fn += f.sum().item()
        per_img.extend(((2 * t + 1e-6) / (2 * t + p + f + 1e-6)).cpu().tolist())
    return {
        "micro_dice": round(2 * tp / max(2 * tp + fp + fn, 1e-6), 5),
        "mean_dice": round(float(np.mean(per_img)), 5),
        "n": len(per_img),
    }


def split_caption(cap: str):
    """Return (prefix, location) where location is the trailing location clause."""
    m = LOC_PAT.search(cap)
    if not m:
        return cap, None
    loc = m.group(1)
    prefix = cap[: m.start(1)].rstrip().rstrip(",").rstrip()
    return prefix, loc


def main():
    cfg = config.load_cfg_from_cfg_file("./config/training.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LanGuideMedSegWrapper(cfg)
    sd = torch.load("./save_model/official_full.ckpt", map_location="cpu")["state_dict"]
    model.load_state_dict(sd, strict=False)
    model = model.to(device).eval()

    df = pd.read_csv(cfg.train_csv_path)
    caps = list(df["Description"].fillna("").astype(str))
    cut = int(0.8 * len(caps))
    valid_caps = caps[cut:]
    n_valid = len(valid_caps)

    ds = QaTa(csv_path=cfg.train_csv_path, root_path=cfg.train_root_path,
              tokenizer=cfg.bert_type, image_size=cfg.image_size, mode="valid")
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4)
    assert len(ds) == n_valid, (len(ds), n_valid)

    results = {}

    print("\n=== A. baseline: original full caption ===", flush=True)
    r = evaluate(model, dl, device)
    results["A_original"] = r
    print(f"  micro={r['micro_dice']:.5f} mean={r['mean_dice']:.5f}", flush=True)

    # collect all location clauses to sample wrong ones from
    locs = []
    for c in caps:
        _, l = split_caption(c)
        if l:
            locs.append(l)
    print(f"  [info] parsed location clauses: {len(locs)}/{len(caps)}", flush=True)

    rng = random.Random(42)

    # B. shuffle location across images (same format, wrong content)
    print("\n=== B. full format + SHUFFLED location (wrong semantics) ===", flush=True)
    shuf = locs[:]
    rng.shuffle(shuf)
    caps_b = []
    for i, c in enumerate(valid_caps):
        prefix, loc = split_caption(c)
        if loc is None:
            caps_b.append(c)
        else:
            caps_b.append(f"{prefix}, {shuf[i % len(shuf)]}.")
    r = evaluate(model, dl, device, caps_override=caps_b)
    results["B_shuffled_location"] = r
    print(f"  micro={r['micro_dice']:.5f} mean={r['mean_dice']:.5f}", flush=True)

    # C. constant location for all images
    print("\n=== C. full format + CONSTANT location (all left lung) ===", flush=True)
    caps_c = []
    for c in valid_caps:
        prefix, loc = split_caption(c)
        caps_c.append(c if loc is None else f"{prefix}, all left lung.")
    r = evaluate(model, dl, device, caps_override=caps_c)
    results["C_constant_location"] = r
    print(f"  micro={r['micro_dice']:.5f} mean={r['mean_dice']:.5f}", flush=True)

    # D. full caption but location clause deleted
    print("\n=== D. full format WITHOUT location clause ===", flush=True)
    caps_d = []
    for c in valid_caps:
        prefix, loc = split_caption(c)
        caps_d.append(c if loc is None else f"{prefix}.")
    r = evaluate(model, dl, device, caps_override=caps_d)
    results["D_no_location_clause"] = r
    print(f"  micro={r['micro_dice']:.5f} mean={r['mean_dice']:.5f}", flush=True)

    # E. prefix replaced by a generic filler, keep true location
    print("\n=== E. GENERIC prefix + true location ===", flush=True)
    caps_e = []
    for c in valid_caps:
        prefix, loc = split_caption(c)
        caps_e.append(c if loc is None else
                      f"Bilateral pulmonary infection, two infected areas, {loc}.")
    r = evaluate(model, dl, device, caps_override=caps_e)
    results["E_generic_prefix"] = r
    print(f"  micro={r['micro_dice']:.5f} mean={r['mean_dice']:.5f}", flush=True)

    out = Path("./experiments/textfree_decisive.json")
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    print("\n" + "=" * 70)
    print("DECISIVE: is text gain semantic (location) or format-driven?")
    print("=" * 70)
    base = results["A_original"]["micro_dice"]
    for k, v in results.items():
        print(f"{k:26s} micro={v['micro_dice']:.5f}  Δ={100*(v['micro_dice']-base):+.2f}pp")
    print("=" * 70)
    print("If B/C ≈ A  -> location content is IGNORED (format-driven only)")
    print("If B/C << A -> location content matters (semantic channel works)")
    print("=" * 70)


if __name__ == "__main__":
    main()
