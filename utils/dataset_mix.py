"""Medical + natural referring mix dataset for Exp3."""

from __future__ import annotations

import json
import os
from typing import List, Optional

import numpy as np
import torch
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    NormalizeIntensityd,
    RandZoomd,
    Resized,
    ToTensord,
)
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from utils.dataset import QaTa


class ReferManifest(Dataset):
    """Natural-domain referring samples from prepare_refer_mix manifest.jsonl."""

    def __init__(
        self,
        manifest_path: str,
        tokenizer: str,
        image_size=(224, 224),
        text_max_length: int = 24,
        mode: str = "train",
    ):
        self.mode = mode
        self.image_size = image_size
        self.text_max_length = int(text_max_length)
        self.rows = []
        with open(manifest_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))
        if not self.rows:
            raise RuntimeError(f"empty refer manifest: {manifest_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True)

    def __len__(self):
        return len(self.rows)

    def _encode(self, caption: str):
        out = self.tokenizer.encode_plus(
            caption,
            padding="max_length",
            max_length=self.text_max_length,
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return out["input_ids"].squeeze(0), out["attention_mask"].squeeze(0)

    def __getitem__(self, idx):
        r = self.rows[idx % len(self.rows)]
        # RGB uint8 → float CHW via PIL + numpy (match QaTa intensity scale roughly)
        img = np.array(Image.open(r["image"]).convert("RGB"), dtype=np.float32)
        msk = np.array(Image.open(r["mask"]).convert("L"), dtype=np.float32)
        # resize
        img_t = torch.from_numpy(img).permute(2, 0, 1) / 255.0  # 3,H,W in [0,1]
        msk_t = torch.from_numpy(msk)[None, ...] / 255.0
        # bilinear / nearest resize
        img_t = torch.nn.functional.interpolate(
            img_t[None], size=tuple(self.image_size), mode="bilinear", align_corners=False
        )[0]
        msk_t = torch.nn.functional.interpolate(
            msk_t[None], size=tuple(self.image_size), mode="nearest"
        )[0]
        # channel-wise normalize like MONAI NormalizeIntensityd
        for c in range(3):
            ch = img_t[c]
            std = ch.std()
            img_t[c] = (ch - ch.mean()) / (std if float(std) > 1e-6 else 1.0)
        gt = (msk_t > 0.5).float()
        token, mask = self._encode(str(r["caption"]))
        text = {"input_ids": token, "attention_mask": mask}
        return ([img_t, text], gt)


class MixedReferQaTa(Dataset):
    """Epoch length = medical train size; with prob ``mix_ratio`` draw a natural sample.

    ``mix_ratio`` is the expected fraction of **batch samples** that are natural
    (0 / 0.05 / 0.15 / 0.25). Evaluation should use pure QaTa test — not this class.
    """

    def __init__(
        self,
        medical: QaTa,
        refer: ReferManifest,
        mix_ratio: float = 0.15,
        mix_seed: int = 42,
        natural_loss_weight: float = 1.0,
    ):
        self.medical = medical
        self.refer = refer
        self.mix_ratio = float(mix_ratio)
        self.natural_loss_weight = float(natural_loss_weight)
        self._rng = np.random.RandomState(int(mix_seed) + 7)

    def __len__(self):
        return len(self.medical)

    @staticmethod
    def _ensure_3ch(img: torch.Tensor) -> torch.Tensor:
        """DataLoader needs uniform CxHxW in a batch; model also accepts 3ch."""
        if img.dim() != 3:
            raise RuntimeError(f"expected CHW image, got {tuple(img.shape)}")
        if img.shape[0] == 1:
            return img.repeat(3, 1, 1)
        if img.shape[0] == 3:
            return img
        raise RuntimeError(f"unsupported image channels: {img.shape[0]}")

    def __getitem__(self, idx):
        if self.mix_ratio > 0 and self._rng.rand() < self.mix_ratio:
            (xt, gt) = self.refer[int(self._rng.randint(0, len(self.refer)))]
        else:
            (xt, gt) = self.medical[idx]
        img, text = xt
        img = self._ensure_3ch(img)
        # Unify GT to Long for torchmetrics (float triggers: "target has to be an integer tensor")
        gt = (gt > 0.5).long() if gt.is_floating_point() else gt.long()
        text = {
            "input_ids": text["input_ids"].long(),
            "attention_mask": text["attention_mask"].long(),
        }
        return ([img.float(), text], gt)
