#!/usr/bin/env python3
"""Zero-training precheck: do bounds from a separately trained model help official_notext?

Bounds come from the notext_bound_prior head (different weights from official_notext).
Fusion on official_notext probs; floor / lambda picked on valid (train last 20%), reported on test.
Controls: bounds from official_notext's own pred (self), and GT bounds (oracle).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import utils.config as config
from engine.wrapper import LanGuideMedSegWrapper
from utils.dataset import QaTa

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from train_indep_bound import OUT_DIR as R18_DIR, IndepBound

OUT = os.path.join(ROOT, "experiments/indep_bound_precheck.json")
BOUND_CKPT = "./outputs/runs/1220_0909_notext_bound_prior_bs32/checkpoints/best.ckpt"
NOTEXT_CKPT = "./save_model/official_notext.ckpt"


def load(variant, ckpt, cfg):
    cfg.model_variant = variant
    m = LanGuideMedSegWrapper(cfg)
    m.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"], strict=True)
    return m.cuda().eval()


def band_map(mask, exist_thr=10.0, tau=0.03):
    """mask [B,1,H,W] MONAI space (dim2 horizontal, dim3 vertical) -> soft per-side vertical band."""
    B, _, H, W = mask.shape
    grid = torch.linspace(0, 1, W, device=mask.device).view(1, -1)
    out = torch.zeros(mask.shape, device=mask.device)
    for sl in (slice(0, H // 2), slice(H // 2, H)):
        mass = (mask[:, 0, sl, :] > 0.5).float().sum(1)
        area = mass.sum(1)
        cdf = mass.cumsum(1) / area.clamp_min(1).unsqueeze(1)
        top = (cdf < 0.02).float().sum(1) / (W - 1)
        bot = (cdf < 0.98).float().sum(1) / (W - 1)
        prof = torch.sigmoid((grid - top.view(-1, 1)) / tau) * torch.sigmoid((bot.view(-1, 1) - grid) / tau)
        prof = prof * (area >= exist_thr).float().view(-1, 1)
        out[:, 0, sl, :] = prof.unsqueeze(1)
    return out


@torch.no_grad()
def collect(mode, cfg, notext, bound, r18):
    csv = "./data/prompt_gran/%s_no_text.csv" % ("test" if mode == "test" else "train")
    root = cfg.test_root_path if mode == "test" else cfg.train_root_path
    ds = QaTa(csv_path=csv, root_path=root, tokenizer=cfg.bert_type, image_size=cfg.image_size, mode=mode)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4)
    P, PRI, Y = [], {"indep": [], "r18": [], "self": [], "oracle": []}, []
    for (img, txt), y in dl:
        img, y = img.cuda(), y.cuda()
        txt = {k: v.cuda() for k, v in txt.items()}
        p = notext([img, txt])
        p = p[0] if isinstance(p, (tuple, list)) else p
        x3 = img.repeat(1, 3, 1, 1) if img.size(1) == 1 else img
        _, prior, _ = bound.model._predict_bounds_and_prior(bound.model.encoder(x3)["feature"])
        P.append(p.half().cpu())
        PRI["indep"].append(prior.half().cpu())
        PRI["r18"].append(r18.prior(img).half().cpu())
        PRI["self"].append(band_map(p).half().cpu())
        PRI["oracle"].append(band_map(y).half().cpu())
        Y.append((y > 0.5).cpu())
    return torch.cat(P), {k: torch.cat(v) for k, v in PRI.items()}, torch.cat(Y)


def fuse(p, prior, kind, a):
    p, prior = p.float(), prior.float()
    if kind == "gate":
        return p * (a + (1 - a) * prior)
    lp = torch.log(prior.clamp(0.05, 0.99) / 0.35)
    return torch.sigmoid(torch.logit(p.clamp(1e-4, 1 - 1e-4)) + a * lp)


def micro(pred, y):
    pb = pred > 0.5
    tp = float((pb & y).sum())
    fp = float((pb & ~y).sum())
    fn = float((~pb & y).sum())
    return {"dice": round(2 * tp / (2 * tp + fp + fn), 4), "iou": round(tp / (tp + fp + fn), 4)}


def main():
    os.chdir(ROOT)
    cfg = config.load_cfg_from_cfg_file("./config/training.yaml")
    notext = load("base", NOTEXT_CKPT, cfg)
    bound = load("bound_prior", BOUND_CKPT, cfg)
    r18 = IndepBound(pretrained=False)
    r18.load_state_dict(torch.load(os.path.join(R18_DIR, "best.pt"), map_location="cpu"))
    r18 = r18.cuda().eval()
    data = {m: collect(m, cfg, notext, bound, r18) for m in ("valid", "test")}
    grid = [("gate", a) for a in (0.0, 0.2, 0.35, 0.5, 0.7)] + [("logit", a) for a in (0.25, 0.5, 1.0, 2.0)]
    res = {"base": {m: micro(data[m][0], data[m][2]) for m in data}, "fused": {}}
    for src in ("indep", "r18", "self", "oracle"):
        best = max(grid, key=lambda g: micro(fuse(data["valid"][0], data["valid"][1][src], *g), data["valid"][2])["dice"])
        res["fused"][src] = {
            "pick": list(best),
            "valid": micro(fuse(data["valid"][0], data["valid"][1][src], *best), data["valid"][2]),
            "test": micro(fuse(data["test"][0], data["test"][1][src], *best), data["test"][2]),
        }
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
