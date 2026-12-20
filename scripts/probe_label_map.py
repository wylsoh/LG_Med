#!/usr/bin/env python3
"""Zero-training probe: better location labels from official_notext preds.

Per lung side, from a pred mask:
  hard     current lung3_scope rule (1% occupancy, cover>=0.5 -> all)
  map_ln   MAP over side labels; likelihood = Gaussian on logit(centroid),
           logit(vertical span), logit(cover)  (logit-normal, bounded vars)
  pca_rule PCA on GT vertical profiles, denoise pred profile, then same rule
  map_pca  MAP with Gaussian on PCA scores + logit(cover)

Prior: train 80% GT labels. Likelihood / k: train 20% (valid split, unseen by
notext). Report: test side acc, caption exact, KL(label marginal || GT).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

import utils.config as config
from build_lung3_scope_labels import LATERAL, bits_to_sgseg, scope_caption, side_cover, side_label
from engine.wrapper import LanGuideMedSegWrapper
from plot_lung_relative_stats import CACHE_DIR, load_cache
from plot_zone_error_stats import mask_to_bits_lung
from utils.dataset import QaTa

from PIL import Image

OUT = os.path.join(ROOT, "experiments/label_map_probe.json")
PRED_NPZ = "/tmp/notext_preds_%s.npz"
GT_ROOT = {
    "valid": "/root/autodl-tmp/data/QaTa-COV19-v2/Train/GTs",
    "test": "/root/autodl-tmp/data/QaTa-COV19-v2/Test/GTs",
    "train": "/root/autodl-tmp/data/QaTa-COV19-v2/Train/GTs",
}
SIDES = ("left", "right")
LABELS = [
    "none", "upper", "middle", "lower", "midlower",
    "upper_middle", "upper_lower", "upper_midlower", "all",
]
ZONES_OF = {
    "none": (), "upper": (0,), "middle": (1,), "lower": (2,), "midlower": (1, 2),
    "upper_middle": (0, 1), "upper_lower": (0, 2), "upper_midlower": (0, 1, 2), "all": (0, 1, 2),
}
B = 24
EPS = 1e-3


def logit(v):
    v = np.clip(v, EPS, 1 - EPS)
    return np.log(v / (1 - v))


@torch.no_grad()
def notext_preds(split):
    path = PRED_NPZ % split
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return list(z["names"]), np.unpackbits(z["bits"], axis=-1)[..., :224].astype(bool)
    cfg = config.load_cfg_from_cfg_file("./config/training.yaml")
    csv = "./data/prompt_gran/%s_no_text.csv" % ("test" if split == "test" else "train")
    root = cfg.test_root_path if split == "test" else cfg.train_root_path
    ds = QaTa(csv_path=csv, root_path=root, tokenizer=cfg.bert_type,
              image_size=cfg.image_size, mode="test" if split == "test" else "valid")
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4)
    model = LanGuideMedSegWrapper(cfg)
    model.load_state_dict(torch.load("./save_model/official_notext.ckpt", map_location="cpu")["state_dict"])
    model = model.cuda().eval()
    out = []
    for x, _y in dl:
        image, text = x
        text = {k: v.cuda() for k, v in text.items()} if isinstance(text, dict) else text
        pred = model([image.cuda(), text])
        pred = pred[0] if isinstance(pred, (tuple, list)) else pred
        out.append((pred[:, 0] > 0.5).cpu().numpy().transpose(0, 2, 1))
    preds = np.concatenate(out)
    names = list(ds.image_list)
    np.savez_compressed(path, names=np.array(names), bits=np.packbits(preds, axis=-1))
    del model
    torch.cuda.empty_cache()
    return names, preds


def side_feats(m, lung):
    rows = np.where(lung.any(1))[0]
    if rows.size == 0:
        return None
    top, bot = int(rows.min()), int(rows.max())
    span = max(bot - top, 1)
    yy = np.arange(top, bot + 1)
    r = (yy - top) / span
    la_r = lung[top : bot + 1].sum(1).astype(float)
    ia_r = (m & lung)[top : bot + 1].sum(1).astype(float)
    bins = np.clip((r * B).astype(int), 0, B - 1)
    la = np.bincount(bins, la_r, B)
    ia = np.bincount(bins, ia_r, B)
    prof = ia / np.maximum(la, 1.0)
    area = ia_r.sum()
    f = {"prof": prof, "la": la, "cover": float(area / max(la.sum(), 1.0)), "empty": area == 0}
    if area > 0:
        cdf = np.cumsum(ia_r) / area
        t = r[min(np.searchsorted(cdf, 0.02), len(r) - 1)]
        b = r[min(np.searchsorted(cdf, 0.98), len(r) - 1)]
        f.update(c=float((ia_r * r).sum() / area), s=float(max(b - t, 0.0)))
    return f


def prof_label(prof, la, side):
    bits = np.zeros(6, dtype=np.float32)
    si = SIDES.index(side)
    per = B // 3
    for zi in range(3):
        sl = slice(zi * per, (zi + 1) * per)
        if (prof[sl] * la[sl]).sum() / max(la[sl].sum(), 1.0) > 0.01:
            bits[zi * 2 + si] = 1.0
    cover = float((prof * la).sum() / max(la.sum(), 1.0))
    return side_label(bits, side, cover)


class QDA:
    def __init__(self, X, y, prior, shrink=10.0):
        self.classes = [k for k in LABELS if (y == k).sum() >= 2]
        pooled = np.cov(X.T) + 1e-4 * np.eye(X.shape[1])
        self.params = {}
        for k in self.classes:
            Xk = X[y == k]
            n = len(Xk)
            cov = np.cov(Xk.T) if n > 2 else pooled
            cov = (n * cov + shrink * pooled) / (n + shrink) + 1e-4 * np.eye(X.shape[1])
            self.params[k] = (Xk.mean(0), np.linalg.inv(cov), np.linalg.slogdet(cov)[1])
        self.logp = {k: np.log(prior.get(k, 0.0) + 1e-4) for k in self.classes}

    def predict(self, X):
        scores = []
        for k in self.classes:
            mu, icov, ld = self.params[k]
            d = X - mu
            scores.append(-0.5 * np.einsum("ij,jk,ik->i", d, icov, d) - 0.5 * ld + self.logp[k])
        return np.array(self.classes)[np.argmax(np.stack(scores, 1), 1)]


def collect(split, names, preds, gt_df):
    recs = []
    gt_map = gt_df.set_index("Image")
    for name, m in zip(names, preds):
        if name in LATERAL:
            continue
        lungs = load_cache(CACHE_DIR, name)
        bits = mask_to_bits_lung(m, lungs)
        for side in SIDES:
            lung = lungs[side]["lung"]
            f = side_feats(m, lung)
            if f is None:
                continue
            f.update(
                name=name, side=side,
                gt=gt_map.loc[name, side + "_label"],
                hard=side_label(bits, side, side_cover(m, lung)),
            )
            recs.append(f)
    return recs


def gt_profiles(train_df):
    profs = []
    root = GT_ROOT["train"]
    for name in train_df.Image:
        if name in LATERAL:
            continue
        gt = np.array(Image.open(os.path.join(root, name))) > 127
        lungs = load_cache(CACHE_DIR, name)
        for side in SIDES:
            f = side_feats(gt, lungs[side]["lung"])
            if f is not None and not f["empty"]:
                profs.append(f["prof"])
    return np.array(profs)


def ln_feats(recs):
    return np.array([[logit(r["c"]), logit(r["s"]), logit(r["cover"])] for r in recs])


def pca_feats(recs, mean, comps):
    P = np.array([r["prof"] for r in recs])
    return np.c_[(P - mean) @ comps.T, logit(np.array([r["cover"] for r in recs]))]


def pca_rule(recs, mean, comps):
    out = []
    for r in recs:
        if r["empty"]:
            out.append("none")
            continue
        rec = np.clip(mean + ((r["prof"] - mean) @ comps.T) @ comps, 0.0, 1.0)
        out.append(prof_label(rec, r["la"], r["side"]))
    return np.array(out)


def run_map(model, X, recs):
    pred = np.array(["none"] * len(recs), dtype=object)
    ne = np.array([not r["empty"] for r in recs])
    if ne.any():
        pred[ne] = model.predict(X[ne])
    return pred


def score(recs, pred):
    gt = np.array([r["gt"] for r in recs])
    side_acc = float((pred == gt).mean())
    by_img = {}
    for r, p in zip(recs, pred):
        by_img.setdefault(r["name"], []).append(p == r["gt"])
    cap = float(np.mean([all(v) for v in by_img.values()]))
    kl = 0.0
    for side in SIDES:
        idx = np.array([r["side"] == side for r in recs])
        p = np.array([(pred[idx] == k).mean() for k in LABELS]) + 1e-3
        q = np.array([(gt[idx] == k).mean() for k in LABELS]) + 1e-3
        p, q = p / p.sum(), q / q.sum()
        kl += 0.5 * float((p * np.log(p / q)).sum())
    return {"side_acc": round(side_acc, 4), "caption_exact": round(cap, 4), "kl_to_gt": round(kl, 4)}


def main():
    os.chdir(ROOT)
    train_df = pd.read_csv("./data/prompt_gran/train_location_lung3_scope.csv")
    test_df = pd.read_csv("./data/prompt_gran/test_location_lung3_scope.csv")
    cut = int(0.8 * len(train_df))
    fit_df = train_df.iloc[:cut]

    print("infer notext valid/test", flush=True)
    v_names, v_preds = notext_preds("valid")
    t_names, t_preds = notext_preds("test")
    assert v_names == list(train_df.Image.iloc[cut:]) and t_names == list(test_df.Image)

    lab = pd.concat([fit_df.left_label, fit_df.right_label])
    prior = (lab.value_counts() / len(lab)).to_dict()

    print("features", flush=True)
    val = collect("valid", v_names, v_preds, train_df)
    tst = collect("test", t_names, t_preds, test_df)
    P = gt_profiles(fit_df)
    mean = P.mean(0)
    _, sv, vt = np.linalg.svd(P - mean, full_matrices=False)
    evr = (sv ** 2) / (sv ** 2).sum()

    res = {"n_val_sides": len(val), "n_test_sides": len(tst),
           "pca_explained": [round(float(v), 4) for v in np.cumsum(evr)[:8]], "val": {}, "test": {}}
    for name, recs in (("val", val), ("test", tst)):
        res[name]["hard"] = score(recs, np.array([r["hard"] for r in recs]))
        res[name]["prof_rule_raw"] = score(
            recs, np.array(["none" if r["empty"] else prof_label(r["prof"], r["la"], r["side"]) for r in recs]))

    v_ne = [r for r in val if not r["empty"]]
    y_ne = np.array([r["gt"] for r in v_ne])
    ln = QDA(ln_feats(v_ne), y_ne, prior)
    for name, recs in (("val", val), ("test", tst)):
        X = np.zeros((len(recs), 3))
        ne = [i for i, r in enumerate(recs) if not r["empty"]]
        X[ne] = ln_feats([recs[i] for i in ne])
        res[name]["map_ln"] = score(recs, run_map(ln, X, recs))

    best = {}
    for k in (2, 3, 4, 6, 8):
        comps = vt[:k]
        res["val"]["pca_rule_k%d" % k] = score(val, pca_rule(val, mean, comps))
        qda = QDA(pca_feats(v_ne, mean, comps), y_ne, prior)
        Xv = np.zeros((len(val), k + 1))
        ne = [i for i, r in enumerate(val) if not r["empty"]]
        Xv[ne] = pca_feats([val[i] for i in ne], mean, comps)
        res["val"]["map_pca_k%d" % k] = score(val, run_map(qda, Xv, val))
        best.setdefault("pca_rule", []).append((res["val"]["pca_rule_k%d" % k]["caption_exact"], k))
        best.setdefault("map_pca", []).append((res["val"]["map_pca_k%d" % k]["caption_exact"], k))
    k_rule = max(best["pca_rule"])[1]
    k_map = max(best["map_pca"])[1]
    res["k_pca_rule"], res["k_map_pca"] = k_rule, k_map
    res["test"]["pca_rule"] = score(tst, pca_rule(tst, mean, vt[:k_rule]))
    qda = QDA(pca_feats(v_ne, mean, vt[:k_map]), y_ne, prior)
    Xt = np.zeros((len(tst), k_map + 1))
    ne = [i for i, r in enumerate(tst) if not r["empty"]]
    Xt[ne] = pca_feats([tst[i] for i in ne], mean, vt[:k_map])
    map_pca_pred = run_map(qda, Xt, tst)
    res["test"]["map_pca"] = score(tst, map_pca_pred)

    preds = {"map_pca": map_pca_pred}
    Xl = np.zeros((len(tst), 3))
    Xl[ne] = ln_feats([tst[i] for i in ne])
    preds["map_ln"] = run_map(ln, Xl, tst)
    preds["pca_rule"] = pca_rule(tst, mean, vt[:k_rule])
    for tag, pred in preds.items():
        lab_of = {(r["name"], r["side"]): p for r, p in zip(tst, pred)}
        rows = []
        for name in test_df.Image:
            left = lab_of.get((name, "left"), "none")
            right = lab_of.get((name, "right"), "none")
            bits = np.zeros(6, dtype=np.float32)
            for si, s in enumerate((left, right)):
                for zi in ZONES_OF[s]:
                    bits[zi * 2 + si] = 1.0
            rows.append({"Image": name, "Description": scope_caption(left, right),
                         "pseudo_label": json.dumps(bits_to_sgseg(bits)),
                         "left_label": left, "right_label": right})
        pd.DataFrame(rows).to_csv("/tmp/test_scope_gen_%s.csv" % tag, index=False)

    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
