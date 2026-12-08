import os
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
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
from torch.utils.data import Dataset
from transformers import AutoTokenizer

# Default instructional negatives (non-existent targets → empty GT). Train-only.
DEFAULT_NEG_PROMPTS = (
    "No pneumonia or opacity.",
    "Segment pleural effusion.",
    "Segment pneumothorax.",
    "Segment cardiomegaly.",
    "No pulmonary infection.",
)

# CSV column map for Exp1/Exp5 prompt families
FAMILY_COLUMNS = {
    "location": "prompt_location",
    "disease": "prompt_disease",
    "opacity": "prompt_opacity",  # fluffy opacity
    "airspace": "prompt_airspace",  # airspace opacity (Exp5)
    "reason": "prompt_reason",
}


class QaTa(Dataset):

    def __init__(
        self,
        csv_path=None,
        root_path=None,
        tokenizer=None,
        mode="train",
        image_size=[224, 224],
        train_data_pct=100,
        subset_seed=42,
        text_slots=False,
        neg_sample_ratio=0.0,
        neg_prompt=None,
        neg_prompts=None,
        prompt_families=None,
        prompt_family=None,
        text_max_length=24,
    ):

        super(QaTa, self).__init__()

        self.mode = mode
        self.train_data_pct = int(train_data_pct) if train_data_pct is not None else 100
        self.subset_seed = int(subset_seed) if subset_seed is not None else 42
        self.text_slots = bool(text_slots)
        self.text_max_length = int(text_max_length or 24)

        # Train-only negatives (never applied on valid/test official split)
        self.neg_sample_ratio = (
            float(neg_sample_ratio or 0.0) if mode == "train" else 0.0
        )
        if neg_prompts:
            if isinstance(neg_prompts, str):
                self.neg_prompts = [p.strip() for p in neg_prompts.split("|") if p.strip()]
            else:
                self.neg_prompts = list(neg_prompts)
        elif neg_prompt:
            self.neg_prompts = [str(neg_prompt)]
        else:
            self.neg_prompts = list(DEFAULT_NEG_PROMPTS)
        self._neg_rng = np.random.RandomState(self.subset_seed + 17)
        self._fam_rng = np.random.RandomState(self.subset_seed + 31)

        with open(csv_path, "r") as f:
            self.data = pd.read_csv(f)
        # drop unnamed junk columns
        self.data = self.data[
            [c for c in self.data.columns if not str(c).startswith("Unnamed")]
        ].copy()
        self.image_list = list(self.data["Image"])

        # Resolve prompt families
        families = prompt_families
        if families is None and prompt_family:
            families = [prompt_family]
        if families is None:
            families = ["location"]
        if isinstance(families, str):
            families = [x.strip() for x in families.split(",") if x.strip()]
        self.prompt_families: List[str] = list(families)

        # Build per-family caption lists (fallback to Description)
        self.family_captions = {}
        for fam in self.prompt_families:
            col = FAMILY_COLUMNS.get(fam, fam)
            if col in self.data.columns:
                caps = list(self.data[col].fillna("").astype(str))
            elif fam == "location" and "Description" in self.data.columns:
                caps = list(self.data["Description"].fillna("").astype(str))
            elif "Description" in self.data.columns:
                caps = list(self.data["Description"].fillna("").astype(str))
            else:
                raise KeyError(
                    f"prompt family '{fam}' needs column '{col}' or Description in {csv_path}"
                )
            self.family_captions[fam] = caps

        # Primary caption_list kept for backward compat / text_slots
        primary = self.prompt_families[0]
        self.caption_list = list(self.family_captions[primary])

        if mode == "train":
            cut = int(0.8 * len(self.image_list))
            self.image_list = self.image_list[:cut]
            self.caption_list = self.caption_list[:cut]
            for fam in self.family_captions:
                self.family_captions[fam] = self.family_captions[fam][:cut]
            pct = max(1, min(100, self.train_data_pct))
            if pct < 100:
                n = len(self.image_list)
                k = max(1, int(round(n * pct / 100.0)))
                rng = np.random.RandomState(self.subset_seed)
                idx = sorted(rng.choice(n, size=k, replace=False).tolist())
                self.image_list = [self.image_list[i] for i in idx]
                self.caption_list = [self.caption_list[i] for i in idx]
                for fam in self.family_captions:
                    self.family_captions[fam] = [self.family_captions[fam][i] for i in idx]
        elif mode == "valid":
            cut = int(0.8 * len(self.image_list))
            self.image_list = self.image_list[cut:]
            self.caption_list = self.caption_list[cut:]
            for fam in self.family_captions:
                self.family_captions[fam] = self.family_captions[fam][cut:]
        else:
            pass  # test: keep all

        # Fixed family for eval-by-type (no random sampling)
        self.fixed_family: Optional[str] = (
            self.prompt_families[0] if len(self.prompt_families) == 1 else None
        )
        if prompt_family and len(self.prompt_families) == 1:
            self.fixed_family = self.prompt_families[0]

        self.root_path = root_path
        self.image_size = image_size
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True)

    def __len__(self):
        return len(self.image_list)

    def set_fixed_family(self, family: Optional[str]) -> None:
        """Lock caption family for grouped evaluation."""
        if family is None:
            self.fixed_family = None
            return
        if family not in self.family_captions:
            raise KeyError(family)
        self.fixed_family = family

    def _pick_family(self) -> str:
        if self.fixed_family:
            return self.fixed_family
        if len(self.prompt_families) == 1:
            return self.prompt_families[0]
        return self.prompt_families[int(self._fam_rng.randint(0, len(self.prompt_families)))]

    def _encode_caption(self, caption: str):
        token_output = self.tokenizer.encode_plus(
            caption,
            padding="max_length",
            max_length=self.text_max_length,
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return token_output["input_ids"], token_output["attention_mask"]

    def __getitem__(self, idx):
        trans = self.transform(self.image_size)

        image = os.path.join(
            self.root_path, "Images", self.image_list[idx].replace("mask_", "")
        )
        gt = os.path.join(self.root_path, "GTs", self.image_list[idx])

        force_neg = self.neg_sample_ratio > 0.0 and self._neg_rng.rand() < self.neg_sample_ratio
        if force_neg:
            caption = self.neg_prompts[int(self._neg_rng.randint(0, len(self.neg_prompts)))]
            family_used = "negative"
        else:
            family_used = self._pick_family()
            caption = self.family_captions[family_used][idx]

        token, mask = self._encode_caption(caption)

        data = {"image": image, "gt": gt, "token": token, "mask": mask}
        data = trans(data)

        image, gt, token, mask = data["image"], data["gt"], data["token"], data["mask"]
        gt = torch.where(gt == 255, 1, 0)
        if force_neg:
            gt = torch.zeros_like(gt)
        text = {"input_ids": token.squeeze(dim=0), "attention_mask": mask.squeeze(dim=0)}

        if self.text_slots and not force_neg:
            from utils.text_slots import slot_prompts

            slots = slot_prompts(caption)
            slotted = {"full": text}
            for key in ("nature", "quantity", "location"):
                ids, am = self._encode_caption(slots[key])
                slotted[key] = {
                    "input_ids": ids.squeeze(0),
                    "attention_mask": am.squeeze(0),
                }
            text = slotted

        return ([image, text], gt)

    def transform(self, image_size=[224, 224]):
        if self.mode == "train":
            return Compose(
                [
                    LoadImaged(["image", "gt"], reader="PILReader"),
                    EnsureChannelFirstd(["image", "gt"]),
                    RandZoomd(
                        ["image", "gt"],
                        min_zoom=0.95,
                        max_zoom=1.2,
                        mode=["bicubic", "nearest"],
                        prob=0.1,
                    ),
                    Resized(["image"], spatial_size=image_size, mode="bicubic"),
                    Resized(["gt"], spatial_size=image_size, mode="nearest"),
                    NormalizeIntensityd(["image"], channel_wise=True),
                    ToTensord(["image", "gt", "token", "mask"]),
                ]
            )
        return Compose(
            [
                LoadImaged(["image", "gt"], reader="PILReader"),
                EnsureChannelFirstd(["image", "gt"]),
                Resized(["image"], spatial_size=image_size, mode="bicubic"),
                Resized(["gt"], spatial_size=image_size, mode="nearest"),
                NormalizeIntensityd(["image"], channel_wise=True),
                ToTensord(["image", "gt", "token", "mask"]),
            ]
        )
