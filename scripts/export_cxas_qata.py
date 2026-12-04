#!/usr/bin/env python3
"""Offline CXAS lung + zone masks for QaTa images.

Requires conda env ``cxas`` (Python>=3.10): ``bash scripts/setup_cxas.sh``.

Writes under ``outputs/anatomy/qata_{train,test}/``:
  {stem}_lung.npz   keys: left_lung, right_lung, lung  (float32 {0,1}, HxW of CXR)
  {stem}_zones.npz  keys: upper/middle/lower × left/right (anatomical L/R)
  manifest.jsonl

Laterality: CXAS uses *patient* left/right (image-right = patient left on PA).
This repo's QaTa/SGSeg prompts use *image* left/right (left half = ``left lung``).
We store both anatomical keys and ``image_left_*`` / ``image_right_*`` aliases.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

# CXAS class names → QaTa field buckets
ZONE_MAP = {
    "upper": ("apical zone lung", "upper zone lung"),
    "middle": ("mid zone lung",),
    "lower": ("lung base",),
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_cfg_roots(config: str):
    root = _repo_root()
    sys.path.insert(0, str(root))
    import utils.config as config_mod

    cfg = config_mod.load_cfg_from_cfg_file(str(root / config))
    return cfg


def _class_index(category_ids: dict, name: str) -> int:
    if name not in category_ids:
        raise KeyError(f"CXAS class missing: {name}")
    return int(category_ids[name])


def _mask_from_preds(seg: np.ndarray, idx: int) -> np.ndarray:
    # seg: (C,H,W) or (H,W,C)
    if seg.ndim != 3:
        raise ValueError(f"unexpected seg shape {seg.shape}")
    if seg.shape[0] < seg.shape[-1] and seg.shape[0] <= 256:
        m = seg[idx]
    else:
        m = seg[..., idx]
    return (m > 0.5).astype(np.float32)


def _resize_mask(m: np.ndarray, hw: tuple) -> np.ndarray:
    h, w = hw
    if m.shape == (h, w):
        return m
    return np.asarray(
        Image.fromarray((m * 255).astype(np.uint8)).resize((w, h), Image.NEAREST),
        dtype=np.float32,
    ) / 255.0


def process_one(model, category_ids, img_path: Path, out_dir: Path) -> dict:
    from cxas.label_mapper import category_ids as _cid  # noqa: F401 — ensure loaded

    pred = model.process_file(str(img_path))
    seg = pred["segmentation_preds"]
    if isinstance(seg, (list, tuple)):
        seg = seg[0]
    if hasattr(seg, "detach"):
        seg = seg.detach().cpu().numpy()
    seg = np.asarray(seg)

    img = np.asarray(Image.open(img_path).convert("L"))
    hw = img.shape

    # anatomical L/R
    a_left = _resize_mask(_mask_from_preds(seg, _class_index(category_ids, "left lung")), hw)
    a_right = _resize_mask(_mask_from_preds(seg, _class_index(category_ids, "right lung")), hw)

    # image-half aliases (QaTa): image-left ≈ anatomical right on PA
    lung = {
        "left_lung_anat": a_left,
        "right_lung_anat": a_right,
        "image_left_lung": a_right,
        "image_right_lung": a_left,
        "lung": np.clip(a_left + a_right, 0, 1),
    }
    stem = img_path.stem
    np.savez_compressed(out_dir / f"{stem}_lung.npz", **lung)

    zones = {}
    for side_anat, side_img in (("left", "image_right"), ("right", "image_left")):
        for field, suffixes in ZONE_MAP.items():
            acc = np.zeros(hw, dtype=np.float32)
            for suf in suffixes:
                cname = f"{side_anat} {suf}"
                # CXAS naming: "left upper zone lung" / "left lung base"
                if suf == "lung base":
                    cname = f"{side_anat} lung base"
                else:
                    cname = f"{side_anat} {suf}"
                try:
                    acc = np.maximum(
                        acc,
                        _resize_mask(
                            _mask_from_preds(seg, _class_index(category_ids, cname)), hw
                        ),
                    )
                except KeyError:
                    continue
            zones[f"{field}_{side_anat}_anat"] = acc
            zones[f"{field}_{side_img}"] = acc

    np.savez_compressed(out_dir / f"{stem}_zones.npz", **zones)
    return {
        "stem": stem,
        "path": str(img_path),
        "lung_frac": float(lung["lung"].mean()),
        "ok": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test", "both"], default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--config", default="./config/training.yaml")
    ap.add_argument("--out-root", default="./outputs/anatomy")
    ap.add_argument("--model", default="M2F_anatomy_v2")
    ap.add_argument("--device", default="cpu", help='gpus arg for CXAS, e.g. "0" or "cpu"')
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    root = _repo_root()
    os.chdir(root)
    cfg = _load_cfg_roots(args.config)

    try:
        from cxas import CXAS
        from cxas.label_mapper import category_ids
    except ImportError as e:
        print("CXAS not importable. Run: bash scripts/setup_cxas.sh", file=sys.stderr)
        print(e, file=sys.stderr)
        return 2

    gpus = "cpu" if args.device in ("cpu", "-1") else str(args.device)
    print(f"[cxas] model={args.model} gpus={gpus}")
    model = CXAS(model_name=args.model, gpus=gpus)

    jobs = []
    if args.split in ("train", "both"):
        jobs.append(("train", cfg.train_csv_path, cfg.train_root_path))
    if args.split in ("test", "both"):
        jobs.append(("test", cfg.test_csv_path, cfg.test_root_path))

    import pandas as pd

    for split, csv_path, data_root in jobs:
        out_dir = Path(args.out_root) / f"qata_{split}"
        out_dir.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(csv_path)
        n = len(df) if not args.limit else min(args.limit, len(df))
        man = open(out_dir / "manifest.jsonl", "a", encoding="utf-8")
        print(f"[{split}] n={n} → {out_dir}")
        for i in tqdm(range(n), desc=split):
            name = str(df.iloc[i]["Image"])
            img_name = name.replace("mask_", "", 1) if name.startswith("mask_") else name
            img_path = Path(data_root) / "Images" / img_name
            stem = Path(img_name).stem
            if args.skip_existing and (out_dir / f"{stem}_lung.npz").is_file():
                continue
            if not img_path.is_file():
                rec = {"stem": stem, "ok": False, "reason": "missing_image"}
                man.write(json.dumps(rec) + "\n")
                continue
            try:
                rec = process_one(model, category_ids, img_path, out_dir)
            except Exception as exc:  # noqa: BLE001 — batch robustness
                rec = {"stem": stem, "ok": False, "reason": str(exc)}
            man.write(json.dumps(rec) + "\n")
            man.flush()
        man.close()
        print(f"[{split}] done → {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
