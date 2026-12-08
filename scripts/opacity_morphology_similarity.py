#!/usr/bin/env python3
"""Multi-morphology similarity: pneumonia lesions vs radiographic texture prototypes.

Prototypes (each = procedural bank ± user photos under data/texture_refs/<name>/):

  cotton        棉絮/棉絮影 — soft multi-blob fluffy opacity
  ggo           磨玻璃影 — hazy semi-transparent veil, vessels still “seen”
  consolidation 实变/白肺 — large homogeneous bright region, low internal texture

For each QaTa image with GT lesion:
  sim(lesion, proto_k), sim(background, proto_k), Δ = sim_les − sim_bg

Outputs under experiments/opacity_morph_sim/
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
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

PROTO_NAMES = ("cotton", "ggo", "consolidation")
PROTO_CN = {
    "cotton": "棉絮影",
    "ggo": "磨玻璃影(GGO)",
    "consolidation": "实变/白肺",
}

# Optional CC0 texture-material downloads (Color/Albedo). Best-effort; skip on fail.
# Prefer seamless fabric / plaster / smoke maps over object photos.
WIKI_REFS = {
    "cotton": [
        # fluffy pile / cotton-like fiber albedo (Poly Haven CC0)
        "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/curly_teddy_natural/curly_teddy_natural_diff_1k.jpg",
        "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/cotton_jersey/cotton_jersey_diff_1k.jpg",
    ],
    "ggo": [
        # matte fine-grain / paper-like haze (ambientCG CC0 Color maps)
        "https://ambientcg.com/get?file=Paper001_1K-JPG.zip",
        "https://ambientcg.com/get?file=Plastic007_1K-JPG.zip",
    ],
    "consolidation": [
        # low-detail bright plaster / paint (ambientCG) + white smoke sprites
        "https://ambientcg.com/get?file=PaintedPlaster001_1K-JPG.zip",
        "https://opengameart.org/sites/default/files/smoke1.png",
        "https://opengameart.org/sites/default/files/smoke2.png",
    ],
}


def _norm01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


def make_cotton(size=128, seed=0) -> np.ndarray:
    """Backlit cotton-batting / fiber-mesh sheet (mid-gray → white), not soft blobs."""
    rng = np.random.RandomState(seed)
    canvas = np.full((size, size), rng.uniform(0.42, 0.55), dtype=np.float64)
    canvas += 0.12 * ndi.gaussian_filter(rng.randn(size, size), sigma=rng.uniform(6, 12))
    for _ in range(rng.randint(120, 200)):
        x0, y0 = rng.uniform(0, size, 2)
        ang = rng.uniform(0, np.pi)
        length = rng.uniform(0.2, 0.9) * size
        thick = rng.uniform(0.7, 2.4)
        amp = rng.uniform(0.04, 0.16)
        wav = rng.uniform(-2.5, 2.5)
        n = max(16, int(length * 0.6))
        ts = np.linspace(0, 1, n)
        xs = x0 + ts * length * np.cos(ang) + wav * np.sin(3 * np.pi * ts) * np.sin(ang)
        ys = y0 + ts * length * np.sin(ang) - wav * np.sin(3 * np.pi * ts) * np.cos(ang)
        for x, y in zip(xs, ys):
            xi, yi = int(round(x)), int(round(y))
            r = int(np.ceil(thick)) + 1
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    xx, yy = xi + dx, yi + dy
                    if 0 <= xx < size and 0 <= yy < size:
                        canvas[yy, xx] += amp * np.exp(
                            -(dx * dx + dy * dy) / (2 * (thick * 0.5) ** 2 + 1e-6)
                        )
    canvas = ndi.gaussian_filter(canvas, 0.7)
    blur = ndi.gaussian_filter(canvas, 4.0)
    canvas = canvas + 0.25 * (canvas - blur)
    lo, hi = np.percentile(canvas, [1, 99])
    canvas = np.clip((canvas - lo) / (hi - lo + 1e-8), 0, 1)
    canvas = 0.25 + 0.75 * canvas
    return (np.clip(canvas, 0, 1) * 255).astype(np.uint8)


def make_ggo(size=128, seed=0) -> np.ndarray:
    """Hazy semi-transparent veil: mid-gray base + fine grain + soft patches."""
    rng = np.random.RandomState(seed)
    base = rng.uniform(0.35, 0.55)
    canvas = np.full((size, size), base, dtype=np.float64)
    # fine frosted grain
    grain = ndi.gaussian_filter(rng.randn(size, size), sigma=0.6)
    canvas += 0.08 * grain
    # soft low-contrast patches (not dense blobs)
    yy, xx = np.mgrid[0:size, 0:size]
    for _ in range(rng.randint(3, 7)):
        cx, cy = rng.uniform(0.15, 0.85, size=2) * size
        s = rng.uniform(0.2, 0.45) * size
        amp = rng.uniform(0.05, 0.18)
        canvas += amp * np.exp(-(((xx - cx) / s) ** 2 + ((yy - cy) / s) ** 2))
    # faint “vessel-like” lines still visible through haze
    for _ in range(rng.randint(2, 5)):
        x0, y0 = rng.randint(0, size, 2)
        ang = rng.uniform(0, np.pi)
        for t in np.linspace(0, size * 0.7, 40):
            x = int(x0 + t * np.cos(ang))
            y = int(y0 + t * np.sin(ang))
            if 1 <= x < size - 1 and 1 <= y < size - 1:
                canvas[y - 1 : y + 2, x - 1 : x + 2] -= 0.03
    canvas = np.clip(_norm01(canvas), 0, 1)
    canvas = ndi.gaussian_filter(canvas, sigma=0.8)
    return (canvas * 255).astype(np.uint8)


def make_consolidation(size=128, seed=0) -> np.ndarray:
    """Large homogeneous bright field ≈ white-lung consolidation."""
    rng = np.random.RandomState(seed)
    canvas = np.zeros((size, size), dtype=np.float64)
    yy, xx = np.mgrid[0:size, 0:size]
    # one dominant bright lobe-like region
    cx, cy = rng.uniform(0.35, 0.65, size=2) * size
    sx, sy = rng.uniform(0.35, 0.55, size=2) * size
    region = np.exp(-(((xx - cx) / sx) ** 4 + ((yy - cy) / sy) ** 4))  # flatter top
    level = rng.uniform(0.75, 0.95)
    canvas = level * region
    # very low internal texture
    canvas += 0.02 * ndi.gaussian_filter(rng.randn(size, size), sigma=4.0)
    # dark outside (aerated lung)
    canvas = _norm01(canvas)
    canvas = ndi.gaussian_filter(canvas, sigma=1.2)
    return (canvas * 255).astype(np.uint8)


MAKERS = {
    "cotton": make_cotton,
    "ggo": make_ggo,
    "consolidation": make_consolidation,
}


def try_download_wiki(proto: str, dest: Path, timeout: int = 12) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for i, url in enumerate(WIKI_REFS.get(proto, [])):
        out = dest / f"wiki_{i:02d}.jpg"
        if out.exists() and out.stat().st_size > 1000:
            n += 1
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "LGMedMorphSim/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
            if len(data) > 1000:
                out.write_bytes(data)
                n += 1
                print(f"[dl] {proto} ← {url[:60]}…", flush=True)
        except Exception as e:
            print(f"[dl-skip] {proto}: {type(e).__name__}", flush=True)
    return n


def load_bank(proto: str, user_root: Path, n_synth: int, size: int, try_wiki: bool):
    user_dir = user_root / proto
    user_dir.mkdir(parents=True, exist_ok=True)
    if try_wiki:
        try_download_wiki(proto, user_dir / "_wiki")
    patches = []
    sources = []
    for sub in (user_dir, user_dir / "_wiki"):
        if not sub.is_dir():
            continue
        for p in sorted(sub.rglob("*")):
            if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
                continue
            try:
                im = np.array(Image.open(p).convert("L").resize((size, size), Image.BILINEAR))
            except Exception:
                continue
            patches.append(im)
            sources.append(f"file:{p.name}")
    maker = MAKERS[proto]
    for i in range(n_synth):
        patches.append(maker(size=size, seed=2000 + hash(proto) % 1000 + i))
        sources.append("synth")
    return patches, sources


def _safe_skew(x: np.ndarray) -> float:
    x = x.astype(np.float64)
    if x.size < 8:
        return 0.0
    m, s = x.mean(), x.std() + 1e-8
    return float(np.mean(((x - m) / s) ** 3))


def extract_features(gray_u8: np.ndarray, mask=None) -> np.ndarray:
    g = gray_u8.astype(np.uint8)
    if mask is not None:
        m = mask.astype(bool)
        if m.sum() < 32:
            return np.zeros(64, dtype=np.float64)
        vals = g[m].astype(np.float64)
        ys, xs = np.where(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        crop = g[y0:y1, x0:x1]
        crop_m = m[y0:y1, x0:x1]
        region = crop.copy()
        region[~crop_m] = int(vals.mean())
    else:
        vals = g.ravel().astype(np.float64)
        region = g
        crop_m = None

    feats = [
        float(vals.mean()) / 255.0,
        float(vals.std()) / 255.0,
        float(np.percentile(vals, 10)) / 255.0,
        float(np.percentile(vals, 90)) / 255.0,
        _safe_skew(vals),
    ]
    lap = ndi.laplace(region.astype(np.float64))
    lap_v = lap[crop_m] if crop_m is not None else lap.ravel()
    feats += [float(np.mean(np.abs(lap_v))) / 255.0, float(np.std(lap_v)) / 255.0]

    lbp = local_binary_pattern(region, P=8, R=1, method="uniform")
    lbp_v = lbp[crop_m] if crop_m is not None else lbp.ravel()
    hist, _ = np.histogram(lbp_v, bins=10, range=(0, 10), density=True)
    feats.extend(hist.tolist())

    q = np.clip((region.astype(np.float64) / 32).astype(np.uint8), 0, 7)
    try:
        glcm = graycomatrix(
            q, distances=[1, 2], angles=[0, np.pi / 4, np.pi / 2], levels=8, symmetric=True, normed=True
        )
        for prop in ("contrast", "homogeneity", "energy", "correlation"):
            feats.append(float(graycoprops(glcm, prop).mean()))
    except Exception:
        feats.extend([0.0, 0.0, 0.0, 0.0])

    for theta in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        for freq in (0.1, 0.25):
            sigma = 3.0
            rad = int(3 * sigma)
            y, x = np.mgrid[-rad : rad + 1, -rad : rad + 1]
            x_t = x * np.cos(theta) + y * np.sin(theta)
            y_t = -x * np.sin(theta) + y * np.cos(theta)
            gb = np.exp(-0.5 * (x_t**2 + y_t**2) / sigma**2) * np.cos(2 * np.pi * freq * x_t)
            resp = ndi.convolve(region.astype(np.float64), gb, mode="reflect")
            rv = resp[crop_m] if crop_m is not None else resp.ravel()
            feats.append(float(np.sqrt(np.mean(rv**2))) / 255.0)

    v = np.asarray(feats, dtype=np.float64)
    if v.size < 64:
        v = np.pad(v, (0, 64 - v.size))
    else:
        v = v[:64]
    return v / (np.linalg.norm(v) + 1e-8)


def cosine(a, b) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def lung_bg_mask(gt: np.ndarray, margin: int = 4) -> np.ndarray:
    lesion = gt.astype(bool)
    dil = ndi.binary_dilation(lesion, iterations=margin * 2)
    ring = dil & ~lesion
    return ring if ring.sum() >= 64 else ~lesion


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default="./data/qata_prompt_exp5/test.csv")
    ap.add_argument("--root", default="../autodl-tmp/data/QaTa-COV19-v2/Test")
    ap.add_argument("--refs", default="./data/texture_refs")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_synth", type=int, default=24)
    ap.add_argument("--try_wiki", action="store_true", help="best-effort download CC analogs")
    ap.add_argument("--out", default="./experiments/opacity_morph_sim")
    args = ap.parse_args()

    out = Path(args.out)
    fig_dir = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(exist_ok=True)
    refs_root = Path(args.refs)

    # README for user texture materials
    readme = refs_root / "README.md"
    refs_root.mkdir(parents=True, exist_ok=True)
    readme.write_text(
        """# 纹理素材参考（推荐 Color / Albedo / Diffuse）

优先放**无缝纹理素材**（不是物体照片）。解压后只需 Color/Albedo 图，转灰度即可；Normal/Roughness 不用。

| 目录 | 影像表现 | 建议纹理类型 | 推荐下载（CC0） |
|------|----------|--------------|-----------------|
| `cotton/` | 棉絮影 | 蓬松绒面、絮状纤维 | [Curly Teddy](https://polyhaven.com/a/curly_teddy_natural) · [Cotton Jersey](https://polyhaven.com/a/cotton_jersey) · [Terry Cloth](https://polyhaven.com/a/terry_cloth) |
| `ggo/` | 磨玻璃 | 细磨砂、半透明纸、哑光塑料 | [Paper001](https://ambientcg.com/view?id=Paper001) · [Plastic007](https://ambientcg.com/view?id=Plastic007) · ambientCG 搜 *frost / paper / plastic* |
| `consolidation/` | 实变/白肺 | 低细节白墙/粉刷、均匀白烟 | [PaintedPlaster001](https://ambientcg.com/view?id=PaintedPlaster001) · [PaintedPlaster017](https://ambientcg.com/view?id=PaintedPlaster017) · [白烟 sprites](https://opengameart.org/content/smoke-vapor-particles) |

放置：`data/texture_refs/<cotton|ggo|consolidation>/*.jpg|png`  
本机也可：`python scripts/opacity_morphology_similarity.py --n 200 --try_wiki`
""",
        encoding="utf-8",
    )

    protos = {}
    bank_meta = {}
    for name in PROTO_NAMES:
        patches, sources = load_bank(name, refs_root, args.n_synth, 128, args.try_wiki)
        feats = np.stack([extract_features(p) for p in patches], 0)
        proto = feats.mean(0)
        proto = proto / (np.linalg.norm(proto) + 1e-8)
        protos[name] = proto
        bank_meta[name] = {
            "n": len(patches),
            "n_file": sum(1 for s in sources if s.startswith("file:")),
            "n_synth": sum(1 for s in sources if s == "synth"),
            "cn": PROTO_CN[name],
        }
        # collage
        cols = 6
        rows = min(4, max(1, (min(len(patches), 24) + cols - 1) // cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.1, rows * 1.1))
        axes = np.atleast_2d(axes)
        for i, ax in enumerate(axes.ravel()):
            ax.axis("off")
            if i < min(len(patches), rows * cols):
                ax.imshow(patches[i], cmap="gray")
        fig.suptitle(f"{name} / {PROTO_CN[name]} bank", fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / f"bank_{name}.png", dpi=120)
        plt.close(fig)
        print(f"[bank] {name}: {bank_meta[name]}", flush=True)

    df = pd.read_csv(args.csv)
    rng = np.random.RandomState(args.seed)
    idxs = list(range(len(df)))
    if args.n and args.n < len(idxs):
        idxs = sorted(rng.choice(len(idxs), args.n, replace=False).tolist())

    root = Path(args.root)
    rows = []
    for j, i in enumerate(idxs):
        name = str(df.iloc[i]["Image"])
        img_path = root / "Images" / name.replace("mask_", "", 1)
        gt_path = root / "GTs" / name
        if not img_path.exists() or not gt_path.exists():
            continue
        gray = np.array(Image.open(img_path).convert("L"))
        gt = np.array(Image.open(gt_path).convert("L"))
        if gt.shape != gray.shape:
            gt = np.array(Image.fromarray(gt).resize(gray.shape[::-1], Image.NEAREST))
        lesion = gt > 127
        if lesion.sum() < 64:
            continue
        bg = lung_bg_mask(lesion)
        f_les = extract_features(gray, lesion)
        f_bg = extract_features(gray, bg)
        row = {"image": name, "lesion_px": int(lesion.sum()), "bg_px": int(bg.sum())}
        best_name, best_delta = None, -1e9
        for pname, proto in protos.items():
            s_l = cosine(f_les, proto)
            s_b = cosine(f_bg, proto)
            dlt = s_l - s_b
            row[f"sim_les_{pname}"] = s_l
            row[f"sim_bg_{pname}"] = s_b
            row[f"delta_{pname}"] = dlt
            if dlt > best_delta:
                best_delta, best_name = dlt, pname
        row["best_proto_by_delta"] = best_name
        rows.append(row)
        if (j + 1) % 50 == 0:
            print(f"[{j+1}/{len(idxs)}] ok={len(rows)}", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(out / "per_image.csv", index=False)

    summary = {"n": int(len(res)), "banks": bank_meta, "prototypes": {}}
    for pname in PROTO_NAMES:
        summary["prototypes"][pname] = {
            "cn": PROTO_CN[pname],
            "mean_sim_lesion": float(res[f"sim_les_{pname}"].mean()),
            "mean_sim_bg": float(res[f"sim_bg_{pname}"].mean()),
            "mean_delta": float(res[f"delta_{pname}"].mean()),
            "frac_lesion_gt_bg": float((res[f"delta_{pname}"] > 0).mean()),
        }
    if len(res):
        vc = res["best_proto_by_delta"].value_counts(normalize=True).to_dict()
        summary["best_proto_share"] = {k: float(v) for k, v in vc.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    if len(res):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
        for ax, pname in zip(axes, PROTO_NAMES):
            ax.hist(res[f"sim_les_{pname}"], bins=28, alpha=0.75, label="lesion")
            ax.hist(res[f"sim_bg_{pname}"], bins=28, alpha=0.75, label="bg")
            ax.set_title(PROTO_CN[pname])
            ax.legend(fontsize=7)
        fig.suptitle("Cosine similarity to morphology prototypes", fontsize=11)
        fig.tight_layout()
        fig.savefig(fig_dir / "sim_hist_all.png", dpi=130)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 3.2))
        means = [summary["prototypes"][p]["mean_delta"] for p in PROTO_NAMES]
        ax.bar([PROTO_CN[p] for p in PROTO_NAMES], means, color=["#6baed6", "#9e9ac8", "#fdae6b"])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel("mean Δ (lesion−bg)")
        ax.set_title("Which morphology fits lesions better?")
        fig.tight_layout()
        fig.savefig(fig_dir / "delta_bars.png", dpi=130)
        plt.close(fig)

        # confusion-like: assigned best proto
        fig, ax = plt.subplots(figsize=(4, 3))
        labels = list(summary.get("best_proto_share", {}).keys())
        vals = [summary["best_proto_share"][k] for k in labels]
        ax.pie(vals, labels=[PROTO_CN.get(k, k) for k in labels], autopct="%1.0f%%")
        ax.set_title("Best prototype by Δ share")
        fig.tight_layout()
        fig.savefig(fig_dir / "best_proto_share.png", dpi=130)
        plt.close(fig)

    print(f"Wrote {out/'per_image.csv'} and {out/'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
