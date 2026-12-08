#!/usr/bin/env python3
"""Cotton / fluffy-texture vs pneumonia-lesion feature similarity (QaTa).

Builds a **cotton-like texture prototype** (procedural fluffy patches, optional
user-provided cotton photos), extracts the same feature vector from:
  - pneumonia GT lesion region
  - non-lesion lung background (control)
then reports cosine similarity / Euclidean distance.

Features (CPU, no GPU required):
  - intensity stats (mean/std/p10/p90/skew)
  - Laplacian / high-freq energy (fluffy edge soft)
  - LBP histogram
  - GLCM Haralick-lite (contrast, homogeneity, energy, correlation)
  - multi-scale Gabor energy

Outputs:
  experiments/cotton_sim/summary.json
  experiments/cotton_sim/per_image.csv
  experiments/cotton_sim/figures/*.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ---------------- cotton prototype ----------------
def make_cotton_patch(size: int = 128, seed: int = 0) -> np.ndarray:
    """Procedural soft fluffy blob field ≈ cotton-wool opacity texture."""
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    canvas = np.zeros((size, size), dtype=np.float64)
    for _ in range(rng.randint(8, 16)):
        cx, cy = rng.uniform(0.2, 0.8, 2) * size
        sx, sy = rng.uniform(0.08, 0.22, 2) * size
        amp = rng.uniform(0.3, 1.0)
        blob = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        canvas += amp * blob
    # soft noise
    noise = ndi.gaussian_filter(rng.randn(size, size), sigma=rng.uniform(1.5, 3.5))
    canvas = canvas + 0.25 * noise
    canvas = (canvas - canvas.min()) / (canvas.max() - canvas.min() + 1e-8)
    canvas = ndi.gaussian_filter(canvas, sigma=1.0)
    return (canvas * 255).astype(np.uint8)


def load_cotton_bank(user_dir, n_synth: int = 32, size: int = 128):
    patches = []
    if user_dir and user_dir.is_dir():
        for p in sorted(user_dir.glob("*")):
            if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
                continue
            im = np.array(Image.open(p).convert("L").resize((size, size), Image.BILINEAR))
            patches.append(im)
    for i in range(n_synth):
        patches.append(make_cotton_patch(size=size, seed=1000 + i))
    return patches


# ---------------- features ----------------
def _safe_skew(x: np.ndarray) -> float:
    x = x.astype(np.float64)
    if x.size < 8:
        return 0.0
    m = x.mean()
    s = x.std() + 1e-8
    return float(np.mean(((x - m) / s) ** 3))


def extract_features(gray_u8: np.ndarray, mask=None) -> np.ndarray:
    """Return L2-normalized feature vector from pixels where mask>0 (or full image)."""
    g = gray_u8.astype(np.uint8)
    if mask is not None:
        m = mask.astype(bool)
        if m.sum() < 32:
            return np.zeros(64, dtype=np.float64)
        vals = g[m].astype(np.float64)
        # crop bbox for texture ops
        ys, xs = np.where(m)
        y0, y1 = ys.min(), ys.max() + 1
        x0, x1 = xs.min(), xs.max() + 1
        crop = g[y0:y1, x0:x1]
        crop_m = m[y0:y1, x0:x1]
        # fill outside mask with local mean to reduce border artifacts
        filled = crop.copy()
        filled[~crop_m] = int(vals.mean())
        region = filled
    else:
        vals = g.ravel().astype(np.float64)
        region = g

    feats: list[float] = []
    # intensity
    feats += [
        float(vals.mean()) / 255.0,
        float(vals.std()) / 255.0,
        float(np.percentile(vals, 10)) / 255.0,
        float(np.percentile(vals, 90)) / 255.0,
        _safe_skew(vals),
    ]
    # high-freq / fluffiness
    lap = ndi.laplace(region.astype(np.float64))
    if mask is not None:
        lap_v = lap[crop_m] if mask is not None else lap.ravel()
    else:
        lap_v = lap.ravel()
    feats += [float(np.mean(np.abs(lap_v))) / 255.0, float(np.std(lap_v)) / 255.0]

    # LBP hist (P=8,R=1) → 10 bins
    lbp = local_binary_pattern(region, P=8, R=1, method="uniform")
    if mask is not None:
        lbp_v = lbp[crop_m]
    else:
        lbp_v = lbp.ravel()
    hist, _ = np.histogram(lbp_v, bins=10, range=(0, 10), density=True)
    feats.extend(hist.tolist())

    # GLCM on quantized crop
    q = (region.astype(np.float64) / 32).astype(np.uint8)
    q = np.clip(q, 0, 7)
    try:
        glcm = graycomatrix(q, distances=[1, 2], angles=[0, np.pi / 4, np.pi / 2], levels=8, symmetric=True, normed=True)
        for prop in ("contrast", "homogeneity", "energy", "correlation"):
            feats.append(float(graycoprops(glcm, prop).mean()))
    except Exception:
        feats.extend([0.0, 0.0, 0.0, 0.0])

    # Gabor energies (4 orientations × 2 freqs)
    for theta in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        for freq in (0.1, 0.25):
            # simple Gabor via gaussian-modulated sinusoid
            sigma = 3.0
            rad = int(3 * sigma)
            y, x = np.mgrid[-rad : rad + 1, -rad : rad + 1]
            x_theta = x * np.cos(theta) + y * np.sin(theta)
            y_theta = -x * np.sin(theta) + y * np.cos(theta)
            gb = np.exp(-0.5 * (x_theta**2 + y_theta**2) / sigma**2) * np.cos(2 * np.pi * freq * x_theta)
            resp = ndi.convolve(region.astype(np.float64), gb, mode="reflect")
            if mask is not None:
                rv = resp[crop_m]
            else:
                rv = resp.ravel()
            feats.append(float(np.sqrt(np.mean(rv**2))) / 255.0)

    v = np.asarray(feats, dtype=np.float64)
    # pad/truncate to fixed 64
    if v.size < 64:
        v = np.pad(v, (0, 64 - v.size))
    else:
        v = v[:64]
    nrm = np.linalg.norm(v) + 1e-8
    return v / nrm


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def lung_background_mask(gt: np.ndarray, margin: int = 4) -> np.ndarray:
    """Rough non-lesion control: dilated lesion ring XOR lesion, clipped to image."""
    lesion = gt.astype(bool)
    dil = ndi.binary_dilation(lesion, iterations=margin * 2)
    # prefer near-lesion lung as control (same anatomy scale)
    ring = dil & ~lesion
    if ring.sum() < 64:
        # fallback: random non-lesion
        ring = ~lesion
    return ring


# ---------------- main ----------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default="./data/qata_prompt_exp5/test.csv")
    ap.add_argument("--root", default="../autodl-tmp/data/QaTa-COV19-v2/Test")
    ap.add_argument("--cotton_dir", default="./data/cotton_refs", help="optional real cotton photos")
    ap.add_argument("--n", type=int, default=200, help="subset size; 0=all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="./experiments/cotton_sim")
    args = ap.parse_args()

    out = Path(args.out)
    fig_dir = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    cotton_patches = load_cotton_bank(Path(args.cotton_dir), n_synth=32, size=128)
    cotton_feats = np.stack([extract_features(p) for p in cotton_patches], axis=0)
    cotton_proto = cotton_feats.mean(axis=0)
    cotton_proto = cotton_proto / (np.linalg.norm(cotton_proto) + 1e-8)
    print(f"[cotton] bank={len(cotton_patches)} (user+synth) proto_dim={cotton_proto.size}", flush=True)

    # save prototype collage
    cols = 8
    rows = max(1, min(4, (len(cotton_patches) + cols - 1) // cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.2))
    axes = np.atleast_2d(axes)
    for i, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if i < len(cotton_patches):
            ax.imshow(cotton_patches[i], cmap="gray")
    fig.suptitle("Cotton / fluffy texture bank (synth ± user)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "cotton_bank.png", dpi=120)
    plt.close(fig)

    df = pd.read_csv(args.csv)
    rng = np.random.RandomState(args.seed)
    idxs = list(range(len(df)))
    if args.n and args.n < len(idxs):
        idxs = sorted(rng.choice(len(idxs), size=args.n, replace=False).tolist())

    root = Path(args.root)
    rows_out = []
    for j, i in enumerate(idxs):
        name = str(df.iloc[i]["Image"])
        img_name = name.replace("mask_", "", 1)
        img_path = root / "Images" / img_name
        gt_path = root / "GTs" / name
        if not img_path.exists() or not gt_path.exists():
            continue
        gray = np.array(Image.open(img_path).convert("L"))
        gt = np.array(Image.open(gt_path).convert("L"))
        # resize gt if needed
        if gt.shape != gray.shape:
            gt = np.array(Image.fromarray(gt).resize(gray.shape[::-1], Image.NEAREST))
        lesion = gt > 127
        if lesion.sum() < 64:
            continue
        bg = lung_background_mask(lesion)
        f_les = extract_features(gray, lesion)
        f_bg = extract_features(gray, bg)
        sim_les = cosine(f_les, cotton_proto)
        sim_bg = cosine(f_bg, cotton_proto)
        rows_out.append(
            {
                "image": name,
                "lesion_px": int(lesion.sum()),
                "bg_px": int(bg.sum()),
                "sim_lesion_cotton": sim_les,
                "sim_bg_cotton": sim_bg,
                "delta_lesion_minus_bg": sim_les - sim_bg,
                "location_span": str(df.iloc[i].get("location_span", "")),
            }
        )
        if (j + 1) % 50 == 0:
            print(f"[{j+1}/{len(idxs)}] n_ok={len(rows_out)}", flush=True)

    res = pd.DataFrame(rows_out)
    csv_path = out / "per_image.csv"
    res.to_csv(csv_path, index=False)

    summary = {
        "n": int(len(res)),
        "cotton_bank_size": len(cotton_patches),
        "mean_sim_lesion_cotton": float(res["sim_lesion_cotton"].mean()) if len(res) else None,
        "mean_sim_bg_cotton": float(res["sim_bg_cotton"].mean()) if len(res) else None,
        "mean_delta_lesion_minus_bg": float(res["delta_lesion_minus_bg"].mean()) if len(res) else None,
        "std_delta": float(res["delta_lesion_minus_bg"].std()) if len(res) else None,
        "frac_lesion_more_cottonlike": float((res["delta_lesion_minus_bg"] > 0).mean()) if len(res) else None,
        "note": (
            "Higher sim_lesion_cotton vs sim_bg_cotton means pneumonia regions "
            "are closer to fluffy/cotton texture prototype than nearby background."
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)

    # plots
    if len(res):
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
        ax[0].hist(res["sim_lesion_cotton"], bins=30, alpha=0.75, label="lesion↔cotton")
        ax[0].hist(res["sim_bg_cotton"], bins=30, alpha=0.75, label="bg↔cotton")
        ax[0].set_xlabel("cosine similarity")
        ax[0].legend()
        ax[0].set_title("Similarity to cotton prototype")
        ax[1].hist(res["delta_lesion_minus_bg"], bins=30, color="steelblue")
        ax[1].axvline(0, color="k", ls="--", lw=1)
        ax[1].set_xlabel("sim(lesion)−sim(bg)")
        ax[1].set_title("Lesion more cotton-like if >0")
        fig.tight_layout()
        fig.savefig(fig_dir / "similarity_hist.png", dpi=130)
        plt.close(fig)

        # top examples
        top = res.sort_values("delta_lesion_minus_bg", ascending=False).head(6)
        fig, axes = plt.subplots(2, 6, figsize=(12, 4.2))
        for k, (_, r) in enumerate(top.iterrows()):
            name = r["image"]
            img_name = name.replace("mask_", "", 1)
            gray = np.array(Image.open(root / "Images" / img_name).convert("L"))
            gt = np.array(Image.open(root / "GTs" / name).convert("L"))
            if gt.shape != gray.shape:
                gt = np.array(Image.fromarray(gt).resize(gray.shape[::-1], Image.NEAREST))
            axes[0, k].imshow(gray, cmap="gray")
            axes[0, k].contour(gt > 127, colors="r", linewidths=0.6)
            axes[0, k].set_title(f"Δ={r['delta_lesion_minus_bg']:.3f}", fontsize=8)
            axes[0, k].axis("off")
            axes[1, k].imshow(gt > 127, cmap="gray")
            axes[1, k].axis("off")
        axes[0, 0].set_ylabel("CXR+GT")
        axes[1, 0].set_ylabel("lesion")
        fig.suptitle("Top cotton-like pneumonia regions (by Δ sim)", fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / "top_cottonlike_lesions.png", dpi=130)
        plt.close(fig)

    print(f"Wrote {csv_path}", flush=True)
    print(f"Figures → {fig_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
