#!/usr/bin/env python3
"""Step 1 zero-training check & cluster artifact builder for Plan A (Auto-Cluster Spatial Prototypes).

- Zero manual thresholds: state 0 = topological empty side (sum == 0), states 1..K-1 = k-means++
  on shape-normalized vertical descriptors [v24, m24_norm, span].
- Evaluates cluster alignment (NMI + top manual labels) vs lung3_scope and zero-training oracle
  gating on official_notext (hyperparameter picked on valid, reported on test).
- Saves leak-free cluster artifacts for pct=100 and pct=25 (exact subset_seed=42 subset).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

import utils.config as config
from probe_indep_bound import NOTEXT_CKPT, fuse, load, micro
from utils.dataset import QaTa

TRAIN_GT = "/root/autodl-tmp/data/QaTa-COV19-v2/Train/GTs"
TEST_GT = "/root/autodl-tmp/data/QaTa-COV19-v2/Test/GTs"
OUT_JSON = os.path.join(ROOT, "experiments/auto_cluster_probe.json")
PROTO_PT = os.path.join(ROOT, "data/auto_spatial_clusters_k%d_pct%d.pt")


def load_monai_gt(gt_dir: str, names: list[str]) -> np.ndarray:
    arr = np.empty((len(names), 224, 224), dtype=bool)
    resample = getattr(Image, "Resampling", Image).NEAREST
    for i, nm in enumerate(names):
        im = Image.open(os.path.join(gt_dir, nm)).resize((224, 224), resample)
        arr[i] = (np.asarray(im) > 127).T
    return arr


def shape_descriptors(masks_monai: np.ndarray):
    """masks_monai [N, 224, 224] -> (desc [N, 2, 49], empty [N, 2], row_any [N, 2, 224])."""
    t = torch.from_numpy(masks_monai.astype(np.float32))
    sides = torch.stack([t[:, :112, :], t[:, 112:, :]], dim=1)  # [N, 2, 112, 224]
    row_any = (sides > 0).float().amax(dim=2)  # [N, 2, 224]
    v24 = F.adaptive_avg_pool1d(row_any, 24)
    mass = sides.sum(dim=2)
    m24 = F.adaptive_avg_pool1d(mass, 24)
    m24_norm = m24 / m24.sum(dim=-1, keepdim=True).clamp_min(1e-6) * 3.0
    span = row_any.mean(dim=-1, keepdim=True) * 2.0
    empty = (sides.sum(dim=(2, 3)) == 0).numpy()
    desc = torch.cat([v24, m24_norm, span], dim=-1).numpy()
    return desc, empty, row_any.numpy()


def kmeans_pp(X: np.ndarray, K: int, n_init: int = 25, max_iter: int = 80, seed: int = 42):
    rng = np.random.RandomState(seed)
    best_inertia, best_labels, best_centers = np.inf, None, None
    N, D = X.shape
    x2 = (X * X).sum(axis=1, keepdims=True)
    for _ in range(n_init):
        centers = np.empty((K, D), dtype=np.float32)
        centers[0] = X[rng.randint(N)]
        d2 = np.maximum(x2[:, 0] + (centers[0] ** 2).sum() - 2.0 * (X @ centers[0]), 0.0)
        for k in range(1, K):
            probs = d2 / max(d2.sum(), 1e-12)
            centers[k] = X[rng.choice(N, p=probs)]
            d2 = np.minimum(d2, np.maximum(x2[:, 0] + (centers[k] ** 2).sum() - 2.0 * (X @ centers[k]), 0.0))
        labels = np.zeros(N, dtype=int)
        for _ in range(max_iter):
            dist = x2 + (centers * centers).sum(axis=1, keepdims=True).T - 2.0 * (X @ centers.T)
            new_labels = dist.argmin(axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for k in range(K):
                sel = X[labels == k]
                if len(sel) > 0:
                    centers[k] = sel.mean(axis=0)
        inertia = float(np.maximum(dist[np.arange(N), labels], 0.0).sum())
        if inertia < best_inertia:
            best_inertia, best_labels, best_centers = inertia, labels.copy(), centers.copy()
    return best_centers, best_labels


def assign_clusters(desc: np.ndarray, empty: np.ndarray, centers: np.ndarray) -> np.ndarray:
    flat = desc.reshape(-1, desc.shape[-1])
    out = np.zeros(len(flat), dtype=int)
    pos = ~empty.reshape(-1)
    x = flat[pos]
    dist = (x * x).sum(1, keepdims=True) + (centers * centers).sum(1, keepdims=True).T - 2.0 * (x @ centers.T)
    out[pos] = 1 + dist.argmin(axis=1)
    return out.reshape(desc.shape[:2])


def fit_spatial_clusters(desc: np.ndarray, empty: np.ndarray, row_any: np.ndarray, K: int, seed: int = 42):
    Kpos = K - 1
    pos_x = desc.reshape(-1, desc.shape[-1])[~empty.reshape(-1)]
    centers, _ = kmeans_pp(pos_x, Kpos, n_init=25, seed=seed)
    v_cent = (centers[:, :24] * np.linspace(0, 1, 24)).sum(1) / np.maximum(centers[:, :24].sum(1), 1e-6)
    order = np.argsort(centers[:, -1] * 0.5 + v_cent * 0.5)
    centers = centers[order].astype(np.float32)

    cls2d = assign_clusters(desc, empty, centers)
    V = np.zeros((K, 224), dtype=np.float32)
    V24 = np.zeros((K, 24), dtype=np.float32)
    counts = np.bincount(cls2d.reshape(-1), minlength=K).astype(np.float32)
    prior_pi = counts / max(counts.sum(), 1.0)
    for k in range(1, K):
        prof = row_any[cls2d == k].mean(axis=0)
        V[k] = np.clip(prof / max(float(np.percentile(prof, 95)), 1e-3), 0.0, 1.0)
        V24[k] = F.adaptive_avg_pool1d(torch.from_numpy(V[k]).view(1, 1, 224), 24).view(24).numpy()
    return centers, V, V24, prior_pi, cls2d


def nmi_score(a: np.ndarray, b: np.ndarray) -> float:
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    joint = np.zeros((ia.max() + 1, ib.max() + 1), dtype=np.float64)
    np.add.at(joint, (ia, ib), 1.0)
    joint /= len(a)
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    mi = float((joint[nz] * np.log(joint[nz] / (pa @ pb)[nz])).sum())
    ha = float(-(pa[pa > 0] * np.log(pa[pa > 0])).sum())
    hb = float(-(pb[pb > 0] * np.log(pb[pb > 0])).sum())
    return 0.0 if (ha + hb) == 0 else 2.0 * mi / (ha + hb)


@torch.no_grad()
def collect_notext_probs(mode: str, cfg, notext):
    csv = "./data/prompt_gran/%s_no_text.csv" % ("test" if mode == "test" else "train")
    root = cfg.test_root_path if mode == "test" else cfg.train_root_path
    ds = QaTa(csv_path=csv, root_path=root, tokenizer=cfg.bert_type, image_size=cfg.image_size, mode=mode)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4)
    P, Y = [], []
    for (img, txt), y in dl:
        p = notext([img.cuda(), {k: v.cuda() for k, v in txt.items()}])
        p = p[0] if isinstance(p, (tuple, list)) else p
        P.append(p.half().cpu())
        Y.append((y > 0.5).cpu())
    return ds.image_list, torch.cat(P), torch.cat(Y)


def compose_vertical_prior(V: np.ndarray, cls2d: np.ndarray) -> torch.Tensor:
    L = np.broadcast_to(V[cls2d[:, 0]][:, None, :], (len(cls2d), 112, 224))
    R = np.broadcast_to(V[cls2d[:, 1]][:, None, :], (len(cls2d), 112, 224))
    return torch.from_numpy(np.concatenate([L, R], axis=1)[:, None, :, :].copy())


def main():
    os.chdir(ROOT)
    train_df = pd.read_csv("./data/prompt_gran/train_location_lung3_scope.csv")
    test_df = pd.read_csv("./data/prompt_gran/test_location_lung3_scope.csv")
    cut = int(0.8 * len(train_df))
    tr_df = train_df.iloc[:cut].reset_index(drop=True)
    va_df = train_df.iloc[cut:].reset_index(drop=True)

    tr_m = load_monai_gt(TRAIN_GT, list(tr_df.Image))
    va_m = load_monai_gt(TRAIN_GT, list(va_df.Image))
    te_m = load_monai_gt(TEST_GT, list(test_df.Image))

    tr_d, tr_e, tr_r = shape_descriptors(tr_m)
    va_d, va_e, _ = shape_descriptors(va_m)
    te_d, te_e, _ = shape_descriptors(te_m)

    tr_scope = np.stack([tr_df.left_label.values, tr_df.right_label.values], 1).reshape(-1)
    te_scope = np.stack([test_df.left_label.values, test_df.right_label.values], 1).reshape(-1)

    cfg = config.load_cfg_from_cfg_file("./config/training.yaml")
    notext = load("base", NOTEXT_CKPT, cfg)
    va_names, va_p, va_y = collect_notext_probs("valid", cfg, notext)
    te_names, te_p, te_y = collect_notext_probs("test", cfg, notext)
    assert va_names == list(va_df.Image) and te_names == list(test_df.Image)

    grid = [("gate", a) for a in (0.0, 0.15, 0.25, 0.35, 0.5)] + [("logit", a) for a in (0.5, 1.0, 1.5)]
    out = {"base": {"valid": micro(va_p, va_y), "test": micro(te_p, te_y)}, "ks": {}}

    for K in (6, 8):
        centers, V, V24, prior_pi, tr_c = fit_spatial_clusters(tr_d, tr_e, tr_r, K, seed=42)
        va_c = assign_clusters(va_d, va_e, centers)
        te_c = assign_clusters(te_d, te_e, centers)

        va_pri = compose_vertical_prior(V, va_c)
        te_pri = compose_vertical_prior(V, te_c)
        best = max(grid, key=lambda g: micro(fuse(va_p, va_pri, *g), va_y)["dice"])
        va_res = micro(fuse(va_p, va_pri, *best), va_y)
        te_res = micro(fuse(te_p, te_pri, *best), te_y)

        summary = []
        for k in range(K):
            sel = tr_scope[tr_c.reshape(-1) == k]
            vals, cnts = np.unique(sel, return_counts=True)
            o = np.argsort(-cnts)
            top3 = [(str(vals[j]), int(cnts[j]), round(float(cnts[j] / len(sel)), 3)) for j in o[:3]]
            sp = round(float(tr_r[tr_c == k].mean()), 3) if k > 0 else 0.0
            cy = round(float((V[k] * np.linspace(0, 1, 224)).sum() / max(V[k].sum(), 1e-6)), 3) if k > 0 else 0.0
            summary.append({
                "cluster": k, "n_sides": int(len(sel)), "prior_prob": round(float(prior_pi[k]), 4),
                "mean_span": sp, "vert_centroid": cy, "top_manual_labels": top3,
            })

        out["ks"][str(K)] = {
            "nmi_vs_manual_train": round(nmi_score(tr_scope, tr_c.reshape(-1)), 4),
            "nmi_vs_manual_test": round(nmi_score(te_scope, te_c.reshape(-1)), 4),
            "oracle_pick": list(best),
            "oracle_valid": va_res,
            "oracle_test": te_res,
            "clusters": summary,
        }

        for pct in (100, 25):
            if pct == 100:
                c_p, V_p, V24_p, pi_p = centers, V, V24, prior_pi
            else:
                n = len(tr_m)
                k_sub = max(1, int(round(n * pct / 100.0)))
                idx = sorted(np.random.RandomState(42).choice(n, size=k_sub, replace=False).tolist())
                c_p, V_p, V24_p, pi_p, _ = fit_spatial_clusters(tr_d[idx], tr_e[idx], tr_r[idx], K, seed=42)
            torch.save(
                {
                    "K": K,
                    "pct": pct,
                    "centers": torch.from_numpy(c_p),
                    "V224": torch.from_numpy(V_p),
                    "V24": torch.from_numpy(V24_p),
                    "prior_pi": torch.from_numpy(pi_p),
                },
                PROTO_PT % (K, pct),
            )
        print(f"K={K}: oracle_test={te_res} NMI={out['ks'][str(K)]['nmi_vs_manual_test']}", flush=True)

    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print("saved", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
