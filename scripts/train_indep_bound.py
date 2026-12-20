#!/usr/bin/env python3
"""Independent bound branch: ResNet18 (ImageNet) on image only -> per side (MONAI dim2 halves)
exist logit + 24-bin vertical occupancy profile. Train = first 80% train csv, best by valid loss.
Fusion with frozen official_notext is evaluated in scripts/probe_indep_bound.py.
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import utils.config as config
from utils.dataset import QaTa

OUT_DIR = "/root/autodl-tmp/LG_Med_runs/indep_bound_r18"
R18_W = os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth")
NBIN = 24


class IndepBound(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        r = torchvision.models.resnet18()
        if pretrained:
            r.load_state_dict(torch.load(R18_W, map_location="cpu"))
        self.body = nn.Sequential(*list(r.children())[:-2])
        self.head = nn.Sequential(
            nn.Conv2d(512, 64, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.Flatten(),
            nn.Dropout(0.3), nn.Linear(64 * 7 * 7, 256), nn.ReLU(inplace=True), nn.Linear(256, 2 * (1 + NBIN)),
        )

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1) if x.size(1) == 1 else x
        return self.head(self.body(x)).view(-1, 2, 1 + NBIN)

    def prior(self, x, size=224):
        """-> [B,1,size,size] soft per-side vertical prior in MONAI space."""
        o = self(x)
        prof = torch.sigmoid(o[..., :1]) * torch.sigmoid(o[..., 1:])
        prof = F.interpolate(prof, size=size, mode="linear", align_corners=False)
        h = size // 2
        return torch.cat([prof[:, :1, None, :].expand(-1, 1, h, -1), prof[:, 1:, None, :].expand(-1, 1, size - h, -1)], 2)


def targets(y, exist_thr=10.0):
    y = (y > 0.5).float()[:, 0]
    H = y.shape[1]
    out = []
    for sl in (slice(0, H // 2), slice(H // 2, H)):
        mass = y[:, sl, :].sum(1)
        exist = (mass.sum(1, keepdim=True) >= exist_thr).float()
        bins = F.adaptive_avg_pool1d((mass > 0).float().unsqueeze(1), NBIN).squeeze(1)
        out.append(torch.cat([exist, bins * exist], 1))
    return torch.stack(out, 1)


def loader(mode, cfg, bs, shuffle):
    csv = "./data/prompt_gran/%s_no_text.csv" % ("test" if mode == "test" else "train")
    root = cfg.test_root_path if mode == "test" else cfg.train_root_path
    ds = QaTa(csv_path=csv, root_path=root, tokenizer=cfg.bert_type, image_size=cfg.image_size, mode=mode)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=8, drop_last=shuffle)


def run_epoch(model, dl, opt=None):
    model.train(opt is not None)
    tot, n, hit, cnt = 0.0, 0, 0.0, 0
    with torch.set_grad_enabled(opt is not None):
        for (img, _), y in dl:
            img, t = img.cuda(), targets(y.cuda())
            o = model(img)
            loss = F.binary_cross_entropy_with_logits(o, t)
            if opt is not None:
                opt.zero_grad()
                loss.backward()
                opt.step()
            tot += float(loss) * img.size(0)
            n += img.size(0)
            hit += float(((o[..., 0] > 0) == (t[..., 0] > 0.5)).sum())
            cnt += t[..., 0].numel()
    return tot / n, hit / cnt


def main(epochs=40, bs=64, lr=3e-4):
    os.chdir(ROOT)
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = config.load_cfg_from_cfg_file("./config/training.yaml")
    tr, va = loader("train", cfg, bs, True), loader("valid", cfg, bs, False)
    model = IndepBound().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, log = 1e9, []
    for ep in range(epochs):
        t0 = time.time()
        tl, ta = run_epoch(model, tr, opt)
        vl, vacc = run_epoch(model, va)
        sched.step()
        log.append({"epoch": ep, "train_loss": round(tl, 4), "val_loss": round(vl, 4), "val_exist_acc": round(vacc, 4)})
        if vl < best:
            best = vl
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "best.pt"))
        print("ep %d train %.4f val %.4f exist_acc %.4f best %.4f (%.0fs)" % (ep, tl, vl, vacc, best, time.time() - t0), flush=True)
    json.dump(log, open(os.path.join(OUT_DIR, "log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
