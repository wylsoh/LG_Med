import json
import os

import numpy as np
import torch
import pandas as pd
from monai.transforms import (AddChanneld, Compose, Lambdad, NormalizeIntensityd,RandCoarseShuffled,RandRotated,RandZoomd,
                              Resized, ToTensord, LoadImaged, EnsureChannelFirstd)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

class QaTa(Dataset):

    def __init__(
        self,
        csv_path=None,
        root_path=None,
        tokenizer=None,
        mode='train',
        image_size=[224, 224],
        train_data_pct=100,
        subset_seed=42,
        text_slots=False,
    ):

        super(QaTa, self).__init__()

        self.mode = mode
        self.train_data_pct = int(train_data_pct) if train_data_pct is not None else 100
        self.subset_seed = int(subset_seed) if subset_seed is not None else 42
        self.text_slots = bool(text_slots)

        with open(csv_path, 'r') as f:
            self.data = pd.read_csv(f)
        self.image_list = list(self.data['Image'])
        # empty Description (paper w/o-text) must stay "" — pandas would otherwise yield NaN
        self.caption_list = list(self.data["Description"].fillna("").astype(str))

        if mode == 'train':
            self.image_list = self.image_list[:int(0.8*len(self.image_list))]
            self.caption_list = self.caption_list[:int(0.8*len(self.caption_list))]
            # Paper-style data-amount ablation: subsample train only (val/test fixed).
            pct = max(1, min(100, self.train_data_pct))
            if pct < 100:
                n = len(self.image_list)
                k = max(1, int(round(n * pct / 100.0)))
                rng = np.random.RandomState(self.subset_seed)
                idx = sorted(rng.choice(n, size=k, replace=False).tolist())
                self.image_list = [self.image_list[i] for i in idx]
                self.caption_list = [self.caption_list[i] for i in idx]
        elif mode == 'valid':
            self.image_list = self.image_list[int(0.8*len(self.image_list)):]
            self.caption_list = self.caption_list[int(0.8*len(self.caption_list)):]
        else:
            pass   # for mode is 'test'

        self.root_path = root_path
        self.image_size = image_size

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True)

    def __len__(self):

        return len(self.image_list)

    def _encode_caption(self, caption: str):
        token_output = self.tokenizer.encode_plus(
            caption,
            padding="max_length",
            max_length=24,
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return token_output["input_ids"], token_output["attention_mask"]

    def __getitem__(self, idx):

        trans = self.transform(self.image_size)

        image = os.path.join(self.root_path,'Images',self.image_list[idx].replace('mask_',''))
        gt = os.path.join(self.root_path,'GTs', self.image_list[idx])
        caption = self.caption_list[idx]

        token, mask = self._encode_caption(caption)

        data = {'image':image, 'gt':gt, 'token':token, 'mask':mask}
        data = trans(data)

        image,gt,token,mask = data['image'],data['gt'],data['token'],data['mask']
        gt = torch.where(gt==255,1,0)
        text = {'input_ids':token.squeeze(dim=0), 'attention_mask':mask.squeeze(dim=0)}

        if self.text_slots:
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

    def transform(self,image_size=[224,224]):

        if self.mode == 'train':  # for training mode
            trans = Compose([
                LoadImaged(["image","gt"], reader='PILReader'),
                EnsureChannelFirstd(["image","gt"]),
                RandZoomd(['image','gt'],min_zoom=0.95,max_zoom=1.2,mode=["bicubic","nearest"],prob=0.1),
                Resized(["image"],spatial_size=image_size,mode='bicubic'),
                Resized(["gt"],spatial_size=image_size,mode='nearest'),
                NormalizeIntensityd(['image'], channel_wise=True),
                ToTensord(["image","gt","token","mask"]),
            ])
        
        else:  # for valid and test mode: remove random zoom
            trans = Compose([
                LoadImaged(["image","gt"], reader='PILReader'),
                EnsureChannelFirstd(["image","gt"]),
                Resized(["image"],spatial_size=image_size,mode='bicubic'),
                Resized(["gt"],spatial_size=image_size,mode='nearest'),
                NormalizeIntensityd(['image'], channel_wise=True),
                ToTensord(["image","gt","token","mask"]),

            ])

        return trans


