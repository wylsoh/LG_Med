#!/usr/bin/env python3
"""Compare 6-zone labels with centroid / bound features on QaTa train masks."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, rankdata, wasserstein_distance

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from plot_centroid_stats import (  # noqa: E402
    CSV_PATH,
    caption_to_bits,
    load_pair,
    named_zones,
    overlap_1d,
    zone_pattern,
)
from plot_error_vs_height import side_centroid  # noqa: E402
from plot_lung_relative_stats import CACHE_DIR, load_cache  # noqa: E402
OUT = os.path.join(ROOT, "experiments/centroid_viz")
SIDES = ("left", "right")


def rel(y, top, bot):
    return (float(y) - top) / (bot - top)


def auroc(score, y):
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=np.float64)
    n1 = int(y.sum())
    n0 = int(len(y) - n1)
    if n0 == 0 or n1 == 0:
        return None
    ranks = rankdata(score)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1))


def fit_logistic(X, y, l2=1.0, steps=40):
    xb = np.c_[np.ones(len(X)), X]
    w = np.zeros(xb.shape[1])
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-np.clip(xb @ w, -30, 30)))
        ww = p * (1.0 - p)
        grad = xb.T @ (p - y) + l2 * np.r_[0.0, w[1:]]
        hess = xb.T @ (xb * ww[:, None]) + l2 * np.diag([0.0] + [1.0] * (xb.shape[1] - 1))
        try:
            w -= np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
    return w


def predict_prob(w, X):
    z = np.c_[np.ones(len(X)), X] @ w
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def cv_metrics(X, y, seed=0):
    rng = np.random.RandomState(seed)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    aucs, bals = [], []
    for k in range(5):
        te = np.concatenate([idx0[k::5], idx1[k::5]])
        tr = np.setdiff1d(np.arange(len(y)), te)
        mu = X[tr].mean(0)
        sd = X[tr].std(0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        w = fit_logistic((X[tr] - mu) / sd, y[tr])
        prob = predict_prob(w, (X[te] - mu) / sd)
        pred = (prob >= 0.5).astype(int)
        aucs.append(auroc(prob, y[te]))
        rec0 = float((pred[y[te] == 0] == 0).mean()) if np.any(y[te] == 0) else 0.0
        rec1 = float((pred[y[te] == 1] == 1).mean()) if np.any(y[te] == 1) else 0.0
        bals.append(0.5 * (rec0 + rec1))
    return {
        "auc_mean": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs)),
        "bal_mean": float(np.mean(bals)),
        "bal_std": float(np.std(bals)),
    }


def lung_thirds(lung):
    ys = np.where(lung)[0]
    top, bot = int(ys.min()), int(ys.max())
    span = max(bot - top + 1, 1)
    bands = []
    for zi in range(3):
        y0 = top + zi * span // 3
        y1 = top + (zi + 1) * span // 3 if zi < 2 else bot + 1
        region = lung.copy()
        region[:y0] = False
        region[y1:] = False
        bands.append(region)
    return bands, float(top), float(bot)


def dice_pr(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = float((pred & gt).sum())
    ps, gs = float(pred.sum()), float(gt.sum())
    dice = 0.0 if ps + gs == 0 else 2.0 * inter / (ps + gs)
    prec = 0.0 if ps == 0 else inter / ps
    rec = 0.0 if gs == 0 else inter / gs
    return dice, prec, rec


def collect():
    df = pd.read_csv(CSV_PATH)
    feat_rows = []
    prior_rows = []
    for _, row in df.iterrows():
        _, gt = load_pair(row.Image)
        lungs = load_cache(CACHE_DIR, row.Image)
        bits = caption_to_bits(row.Description)
        cap_prior = np.zeros_like(gt, dtype=bool)
        bound_prior = np.zeros_like(gt, dtype=bool)
        cent_prior = np.zeros_like(gt, dtype=bool)
        for side in SIDES:
            lung = lungs[side]["lung"]
            if not lung.any():
                continue
            bands, top, bot = lung_thirds(lung)
            named = named_zones(bits, side)
            for zi in named:
                cap_prior |= bands[zi]
            got = side_centroid(gt, lung, side)
            if got is None:
                continue
            _, inf = got
            ys = np.where(inf)[0].astype(np.float64)
            if ys.size == 0 or bot <= top:
                continue
            key = zone_pattern(named)
            mass = []
            for band in bands:
                mass.append(float((inf & band).sum()) / max(float(inf.sum()), 1.0))
            feat_rows.append(
                {
                    "side": side,
                    "zone": key,
                    "cy": rel(ys.mean(), top, bot),
                    "top": rel(ys.min(), top, bot),
                    "bot": rel(ys.max(), top, bot),
                    "span": (float(ys.max()) - float(ys.min())) / (bot - top),
                    "m_up": mass[0],
                    "m_mid": mass[1],
                    "m_low": mass[2],
                }
            )
            y0, y1 = int(ys.min()), int(ys.max())
            band = lung.copy()
            band[:y0] = False
            band[y1 + 1 :] = False
            bound_prior |= band
            cy = float(ys.mean())
            yy = np.arange(gt.shape[0])[:, None]
            sigma = max((y1 - y0) / 2.0, 4.0)
            gauss = np.exp(-0.5 * ((yy - cy) / sigma) ** 2) >= 0.5
            cent_prior |= lung & gauss
        if gt.any():
            prior_rows.append(
                {
                    "cap": dice_pr(cap_prior, gt),
                    "bound": dice_pr(bound_prior, gt),
                    "cent": dice_pr(cent_prior, gt),
                    "cap_area": float(cap_prior.mean()),
                    "bound_area": float(bound_prior.mean()),
                    "cent_area": float(cent_prior.mean()),
                }
            )
    return pd.DataFrame(feat_rows), prior_rows


def summarize_feats(feat):
    out = {}
    cols = ["cy", "top", "bot", "span", "m_low"]
    sets = {
        "centroid": ["cy"],
        "bottom": ["bot"],
        "top_bottom": ["top", "bot"],
        "centroid_bounds": ["cy", "top", "bot"],
        "mass": ["m_up", "m_mid", "m_low"],
        "bottom_mass": ["bot", "m_low"],
    }
    for side in SIDES:
        sub = feat[(feat.side == side) & (feat.zone.isin(["middle", "lower"]))]
        y = (sub.zone == "lower").astype(int).to_numpy()
        dist = {}
        for col in cols:
            a = sub[sub.zone == "middle"][col].to_numpy()
            b = sub[sub.zone == "lower"][col].to_numpy()
            ks = ks_2samp(a, b)
            dist[col] = {
                "med_middle": float(np.median(a)),
                "med_lower": float(np.median(b)),
                "overlap": float(overlap_1d(a, b)),
                "wasserstein": float(wasserstein_distance(a, b)),
                "ks": float(ks.statistic),
                "ks_p": float(ks.pvalue),
                "auroc": auroc(sub[col].to_numpy(), y),
            }
        cv = {name: cv_metrics(sub[c].to_numpy(), y) for name, c in sets.items()}
        out[side] = {
            "n_middle": int((sub.zone == "middle").sum()),
            "n_lower": int((sub.zone == "lower").sum()),
            "dist": dist,
            "cv": cv,
        }
    return out


def summarize_priors(prior_rows):
    out = {}
    for name in ("cap", "bound", "cent"):
        dice = np.array([r[name][0] for r in prior_rows])
        prec = np.array([r[name][1] for r in prior_rows])
        rec = np.array([r[name][2] for r in prior_rows])
        area = np.array([r[name + "_area"] for r in prior_rows])
        out[name] = {
            "dice_mean": float(dice.mean()),
            "precision_mean": float(prec.mean()),
            "recall_mean": float(rec.mean()),
            "area_mean": float(area.mean()),
        }
    out["n"] = len(prior_rows)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    feat, prior_rows = collect()
    stats = {
        "middle_lower": summarize_feats(feat),
        "priors": summarize_priors(prior_rows),
    }
    path = os.path.join(OUT, "zone_vs_bounds.json")
    with open(path, "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
