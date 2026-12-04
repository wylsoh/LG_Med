"""Per-lesion crop dataset (+ optional region-swap perturbation).

Train on connected-component crops with **per-crop** QaTa prompts.
Validation/test should still use full-image ``QaTa`` (see train.py).
"""

from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from agent_prompt.prompt_agent import compose_prompt
from agent_prompt.rich_prompts import format_location


def _binarize(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0]
    return (m > 127) if m.dtype != np.bool_ and m.max() > 1 else (m > 0.5)


def _components(binary: np.ndarray, min_area: int = 32) -> List[np.ndarray]:
    from scipy import ndimage as ndi

    labeled, n = ndi.label(binary.astype(np.uint8), structure=np.ones((3, 3), dtype=np.uint8))
    out = []
    for i in range(1, int(n) + 1):
        comp = labeled == i
        if int(comp.sum()) >= min_area:
            out.append(comp)
    return out


def _bbox(comp: np.ndarray, pad_frac: float = 0.15) -> Tuple[int, int, int, int]:
    ys, xs = np.where(comp)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    h, w = comp.shape
    bh, bw = y1 - y0, x1 - x0
    py, px = int(round(bh * pad_frac)), int(round(bw * pad_frac))
    y0 = max(0, y0 - py)
    x0 = max(0, x0 - px)
    y1 = min(h, y1 + py)
    x1 = min(w, x1 + px)
    return y0, y1, x0, x1


def _zones_from_comp(comp: np.ndarray) -> List[str]:
    h, w = comp.shape
    rows = np.array_split(np.arange(h), 3)
    cols = np.array_split(np.arange(w), 2)
    order = [
        (0, 0, "upper left lung"),
        (1, 0, "middle left lung"),
        (2, 0, "lower left lung"),
        (0, 1, "upper right lung"),
        (1, 1, "middle right lung"),
        (2, 1, "lower right lung"),
    ]
    total = float(comp.sum()) + 1e-6
    zones = []
    for ri, ci, name in order:
        patch = comp[np.ix_(rows[ri], cols[ci])]
        if patch.sum() / total >= 0.08:
            zones.append(name)
    return zones or ["unspecified lung"]


def _prompt_for_comp(comp: np.ndarray) -> str:
    zones = _zones_from_comp(comp)
    loc = format_location(zones)
    left = any("left" in z for z in zones)
    right = any("right" in z for z in zones)
    nature = (
        "Bilateral pulmonary infection"
        if left and right
        else "Unilateral pulmonary infection"
    )
    return compose_prompt(nature, "one infected area", loc)


class QaTaCrop(Dataset):
    """One sample = one infection-region crop (train) with optional swap aug."""

    def __init__(
        self,
        csv_path: str,
        root_path: str,
        tokenizer: str,
        mode: str = "train",
        image_size=(224, 224),
        train_data_pct: int = 100,
        subset_seed: int = 42,
        pad_frac: float = 0.15,
        min_area: int = 32,
        swap_prob: float = 0.0,
        swap_area_tol: float = 0.5,
        seed: int = 42,
    ):
        super().__init__()
        self.mode = mode
        self.root_path = root_path
        self.image_size = tuple(image_size)
        self.pad_frac = float(pad_frac)
        self.min_area = int(min_area)
        self.swap_prob = float(swap_prob) if mode == "train" else 0.0
        self.swap_area_tol = float(swap_area_tol)
        self.rng = np.random.RandomState(int(seed))

        df = pd.read_csv(csv_path)
        images = list(df["Image"])
        # paper 80/20 on train csv
        if mode == "train":
            images = images[: int(0.8 * len(images))]
            pct = max(1, min(100, int(train_data_pct)))
            if pct < 100:
                n = len(images)
                k = max(1, int(round(n * pct / 100.0)))
                idx = sorted(
                    np.random.RandomState(subset_seed).choice(n, size=k, replace=False).tolist()
                )
                images = [images[i] for i in idx]
        elif mode == "valid":
            images = images[int(0.8 * len(images)) :]

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True)

        cache_key = hashlib.md5(
            f"{csv_path}|{root_path}|{mode}|{len(images)}|{train_data_pct}|{subset_seed}|{min_area}|{pad_frac}".encode()
        ).hexdigest()[:12]
        cache_path = Path("data/cache") / f"qata_crops_{mode}_{cache_key}.pkl"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.is_file():
            with open(cache_path, "rb") as f:
                self.records = pickle.load(f)
            print(f"[QaTaCrop] loaded {len(self.records)} crops from {cache_path}", flush=True)
        else:
            self.records: List[Dict] = []
            for i, name in enumerate(images):
                gt_path = os.path.join(root_path, "GTs", name)
                img_path = os.path.join(root_path, "Images", name.replace("mask_", ""))
                if not os.path.isfile(gt_path) or not os.path.isfile(img_path):
                    continue
                mask = np.asarray(Image.open(gt_path).convert("L"))
                binary = _binarize(mask)
                comps = _components(binary, min_area=self.min_area)
                if not comps:
                    if binary.any():
                        comps = [binary]
                    else:
                        continue
                for comp in comps:
                    y0, y1, x0, x1 = _bbox(comp, self.pad_frac)
                    area = float(comp.sum())
                    self.records.append(
                        {
                            "image": img_path,
                            "gt": gt_path,
                            "name": name,
                            "bbox": (y0, y1, x0, x1),
                            "area": area,
                            "prompt": _prompt_for_comp(comp),
                        }
                    )
                if (i + 1) % 500 == 0:
                    print(f"[QaTaCrop] indexed {i+1}/{len(images)} images → {len(self.records)} crops", flush=True)
            with open(cache_path, "wb") as f:
                pickle.dump(self.records, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"[QaTaCrop] wrote {len(self.records)} crops → {cache_path}", flush=True)

        # area buckets for swap partner search
        self._areas = np.array([r["area"] for r in self.records], dtype=np.float64)

    def __len__(self) -> int:
        return len(self.records)

    def _encode(self, caption: str):
        tok = self.tokenizer.encode_plus(
            caption,
            padding="max_length",
            max_length=24,
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return tok["input_ids"].squeeze(0), tok["attention_mask"].squeeze(0)

    def _load_crop(self, rec: Dict) -> Tuple[np.ndarray, np.ndarray, str]:
        img = np.asarray(Image.open(rec["image"]).convert("RGB"))
        gt = _binarize(np.asarray(Image.open(rec["gt"]).convert("L"))).astype(np.float32)
        y0, y1, x0, x1 = rec["bbox"]
        img_c = img[y0:y1, x0:x1]
        gt_c = gt[y0:y1, x0:x1]
        return img_c, gt_c, rec["prompt"]

    def _resize(self, img: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        th, tw = self.image_size
        img_r = np.asarray(Image.fromarray(img).resize((tw, th), Image.BILINEAR))
        gt_r = np.asarray(
            Image.fromarray((gt > 0.5).astype(np.uint8) * 255).resize((tw, th), Image.NEAREST)
        )
        gt_r = (gt_r > 127).astype(np.float32)
        return img_r, gt_r

    def _maybe_swap(
        self, img: np.ndarray, gt: np.ndarray, area: float, prompt: str, idx: int
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        if self.swap_prob <= 0 or self.rng.rand() > self.swap_prob or len(self.records) < 2:
            return img, gt, prompt
        # find partner with similar area
        lo, hi = area * (1 - self.swap_area_tol), area * (1 + self.swap_area_tol)
        cand = np.where((self._areas >= lo) & (self._areas <= hi) & (np.arange(len(self.records)) != idx))[0]
        if len(cand) == 0:
            return img, gt, prompt
        j = int(self.rng.choice(cand))
        img2, gt2, prompt2 = self._load_crop(self.records[j])
        # paste partner lesion into current canvas (resize partner crop to current H×W)
        h, w = gt.shape[:2]
        img2r, gt2r = self._resize(img2, gt2)
        # current canvas already cropped; resize both to same then blend by partner mask
        img_r, _ = self._resize(img, gt)
        # use partner content where partner mask is on
        m = gt2r[..., None] if img_r.ndim == 3 else gt2r
        if img_r.ndim == 3:
            out = img_r.copy()
            out = np.where(gt2r[..., None] > 0.5, img2r, out)
        else:
            out = np.where(gt2r > 0.5, img2r, img_r)
        return out.astype(np.uint8), gt2r.astype(np.float32), prompt2

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img, gt, prompt = self._load_crop(rec)
        img, gt, prompt = self._maybe_swap(img, gt, rec["area"], prompt, idx)
        img, gt = self._resize(img, gt)

        # to CHW float, channel-wise normalize like MONAI-ish
        x = img.astype(np.float32)
        if x.ndim == 2:
            x = np.stack([x, x, x], axis=-1)
        x = x.transpose(2, 0, 1)  # CHW
        for c in range(x.shape[0]):
            ch = x[c]
            mu, sd = float(ch.mean()), float(ch.std()) + 1e-6
            x[c] = (ch - mu) / sd

        token, mask = self._encode(prompt)
        text = {"input_ids": token, "attention_mask": mask}
        # Match QaTa: integer {0,1} mask — torchmetrics Accuracy rejects float targets.
        y = torch.from_numpy((gt[None, ...] > 0.5).astype(np.int64))
        return ([torch.from_numpy(x), text], y)
