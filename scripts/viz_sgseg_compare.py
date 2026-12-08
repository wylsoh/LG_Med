#!/usr/bin/env python3
"""Regenerate SGSeg segmentation comparison panels (upright + ASCII-safe text).

Writes:
  outputs/samples/sgseg_viz/{worst,mid,best}_*.png
  outputs/samples/sgseg_viz/sgseg_gallery.png
  outputs/samples/sgseg_viz/failures/fail*.png
  outputs/samples/sgseg_viz/failures/failure_gallery.png
  outputs/samples/sgseg_viz/failures/failure_stats.json

Run from anywhere:
  cd /root/autodl-tmp/SGSeg && python /root/LG_Med/scripts/viz_sgseg_compare.py
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

SGSEG_ROOT = Path(os.environ.get("SGSEG_ROOT", "/root/autodl-tmp/SGSeg"))
OUT = Path(os.environ.get("SGSEG_VIZ_OUT", "/root/LG_Med/outputs/samples/sgseg_viz"))
CKPT = Path(os.environ.get("SGSEG_CKPT", str(SGSEG_ROOT / "save_model" / "sgseg.ckpt")))
MAX_SCAN_GALLERY = int(os.environ.get("SGSEG_VIZ_SCAN", "256"))

# SGSeg QaTa + MONAI LoadImage(PILReader) leave tensors sideways (head-left).
# Display: 90° clockwise → head-up (laterality "D"/"R" marker lands upper-left).
ROT90_K = 3  # np.rot90 k=3 == 90 deg clockwise


def _add_sgseg_path() -> None:
    root = str(SGSEG_ROOT.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    os.chdir(root)


def upright(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(arr, ROT90_K))


def to_vis(im: np.ndarray) -> np.ndarray:
    if im.shape[0] == 3:
        vis = im.transpose(1, 2, 0)
    else:
        vis = np.repeat(im[0:1].transpose(1, 2, 0), 3, axis=2)
    vis = vis - vis.min()
    if vis.max() > 0:
        vis = vis / vis.max()
    return (vis * 255).astype(np.uint8)


def dice(p: np.ndarray, g: np.ndarray) -> float:
    p = p.astype(bool)
    g = g.astype(bool)
    inter = (p & g).sum()
    s = p.sum() + g.sum()
    return float(2 * inter / s) if s else 1.0


def load_font(size: int) -> ImageFont.ImageFont:
    # Prefer fonts that cover Latin reliably; keep labels ASCII-only.
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def wrap_text(text: str, max_chars: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def caption_lines(prefix: str, text: str, width: int = 96) -> list[str]:
    """Split long captions into at most 2 lines to avoid overlap/cutoff."""
    text = " ".join(str(text).split())
    first = f"{prefix}{text}"
    if len(first) <= width:
        return [first]
    # keep prefix on first line; wrap remainder
    budget = max(24, width - len(prefix))
    words = text.split(" ")
    line1, rest = [], []
    n = 0
    for w in words:
        if n + len(w) + 1 <= budget:
            line1.append(w)
            n += len(w) + 1
        else:
            rest.append(w)
    if not line1:
        return [wrap_text(first, width)]
    l1 = prefix + " ".join(line1)
    if not rest:
        return [l1]
    l2 = wrap_text(" " * len(prefix) + " ".join(rest), width)
    return [l1, l2]


def paint_panel(
    vis: np.ndarray,
    gt: np.ndarray,
    pr: np.ndarray,
    lines: list[str],
    labels=("CXR", "GT", "Pred", "Overlay G/R/Y"),
) -> Image.Image:
    """vis/gt/pr already upright. Overlay: green=GT-only, red=Pred-only, yellow=overlap."""
    h, w = vis.shape[:2]
    gt_rgb = vis.copy()
    pr_rgb = vis.copy()
    ov = vis.copy()
    gt_rgb[gt] = (gt_rgb[gt] * 0.35 + np.array([0, 255, 0]) * 0.65).astype(np.uint8)
    pr_rgb[pr] = (pr_rgb[pr] * 0.35 + np.array([255, 50, 50]) * 0.65).astype(np.uint8)
    both = gt & pr
    only_g = gt & ~pr
    only_p = pr & ~gt
    ov[only_g] = (ov[only_g] * 0.35 + np.array([0, 220, 0]) * 0.65).astype(np.uint8)
    ov[only_p] = (ov[only_p] * 0.35 + np.array([255, 40, 40]) * 0.65).astype(np.uint8)
    ov[both] = (ov[both] * 0.35 + np.array([255, 220, 0]) * 0.65).astype(np.uint8)

    gap = 8
    line_h = 20
    header = 12 + line_h * max(len(lines), 1) + 22
    canvas = Image.new("RGB", (w * 4 + gap * 3, h + header), (18, 18, 18))
    for j, arr in enumerate([vis, gt_rgb, pr_rgb, ov]):
        canvas.paste(Image.fromarray(arr), (j * (w + gap), header))
    draw = ImageDraw.Draw(canvas)
    font = load_font(14)
    font_s = load_font(12)
    for i, line in enumerate(lines):
        if i == 0:
            fill = (255, 255, 255)
        elif line.startswith("GT:"):
            fill = (140, 255, 140)
        elif line.startswith("GEN:"):
            fill = (255, 160, 160)
        else:
            fill = (200, 200, 200)
        draw.text((6, 6 + i * line_h), line, fill=fill, font=font if i == 0 else font_s)
    y_lab = header - 18
    for j, lab in enumerate(labels):
        draw.text((j * (w + gap) + 4, y_lab), lab, fill=(220, 220, 220), font=font_s)
    return canvas


def make_panel_upright(vis_chw_or_hwc: np.ndarray, gt: np.ndarray, pr: np.ndarray, lines: list[str]) -> Image.Image:
    if vis_chw_or_hwc.ndim == 3 and vis_chw_or_hwc.shape[0] in (1, 3):
        vis = to_vis(vis_chw_or_hwc)
    else:
        vis = vis_chw_or_hwc
    vis_u = upright(vis)
    gt_u = upright(gt.astype(bool))
    pr_u = upright(pr.astype(bool))
    return paint_panel(vis_u, gt_u, pr_u, lines)


def stack_gallery(paths: list[Path], out: Path) -> None:
    imgs = [Image.open(p) for p in paths]
    W = min(im.width for im in imgs)
    imgs = [im.resize((W, int(im.height * W / im.width))) for im in imgs]
    gh = sum(im.height for im in imgs) + 4 * (len(imgs) - 1)
    grid = Image.new("RGB", (W, gh), (18, 18, 18))
    y = 0
    for im in imgs:
        grid.paste(im, (0, y))
        y += im.height + 4
    grid.save(out)


def parse_side_zones(cap: str):
    c = cap.lower()
    bi = "bilateral" in c
    uni = "unilateral" in c
    left, right = [], []
    if "left lung" in c:
        pre = c.split("left lung")[0]
        chunk = pre.split(",")[-1]
        for z in ("upper", "middle", "lower"):
            if z in chunk:
                left.append(z)
        if "all left" in c:
            left = ["upper", "middle", "lower"]
    if "right lung" in c:
        m = re.search(r"([a-z ]+?) right lung", c)
        chunk = m.group(1) if m else ""
        for z in ("upper", "middle", "lower"):
            if z in chunk:
                right.append(z)
        if "all right" in c:
            right = ["upper", "middle", "lower"]
    side = "bilateral" if bi else ("unilateral" if uni else "unknown")
    return side, tuple(left), tuple(right)


def mass_side(mask: np.ndarray) -> str:
    if mask.sum() == 0:
        return "none"
    _, W = mask.shape
    left = mask[:, : W // 2].sum()
    right = mask[:, W // 2 :].sum()
    if left > 0.15 * mask.sum() and right > 0.15 * mask.sum():
        return "both"
    return "L" if left >= right else "R"


def spatial_tag(pr: np.ndarray, gt: np.ndarray, d: float) -> str:
    if gt.sum() == 0 and pr.sum() == 0:
        return "both_empty"
    if gt.sum() == 0:
        return "gt_empty"
    if pr.sum() == 0:
        return "pred_empty"
    if d < 0.1:
        def cen(m):
            ys, xs = np.where(m)
            return xs.mean() / m.shape[1], ys.mean() / m.shape[0]

        cxg, cyg = cen(gt)
        cxp, cyp = cen(pr)
        dist = float(np.hypot(cxg - cxp, cyg - cyp))
        if dist > 0.25:
            return "wrong_place"
        if pr.sum() > 3 * gt.sum():
            return "overseg"
        if gt.sum() > 3 * pr.sum():
            return "underseg"
        return "shape_mismatch"
    if d < 0.5:
        return "partial"
    return "good"


def main() -> None:
    _add_sgseg_path()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import utils.config as config
    from engine.wrapper import SGSegWrapper
    from utils.dataset import QaTa

    OUT.mkdir(parents=True, exist_ok=True)
    fail_out = OUT / "failures"
    fail_out.mkdir(parents=True, exist_ok=True)

    cfg = config.load_cfg_from_cfg_file("./config/local.yaml")
    model = SGSegWrapper(cfg)
    model.load_state_dict(torch.load(str(CKPT), map_location="cpu")["state_dict"], strict=True)
    model.eval().cuda()

    ds = QaTa(
        ann_path=cfg.test_ann_path,
        root_path=cfg.test_root_path,
        tokenizer=cfg.bert_type,
        image_size=cfg.image_size,
        mode="test",
    )
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2)

    rows = []
    idx0 = 0
    with torch.no_grad():
        for batch in loader:
            x, y = batch
            image = x[0].cuda()
            gens = model.gen(image)
            pred, _ = model.model.forward([image, gens])
            probs = pred[:, 0].float().cpu().numpy()
            gts = y[:, 0].cpu().numpy()
            imgs = image.cpu().numpy()
            for i in range(probs.shape[0]):
                name = ds.image_list[idx0 + i]
                gt_cap = ds.caption_list[idx0 + i]
                gen = gens[i]
                pr = probs[i] > 0.5
                gt = gts[i] > 0.5
                d = dice(pr, gt)
                gside, gl, gr = parse_side_zones(gt_cap)
                sside, sl, sr = parse_side_zones(gen)
                side_mismatch = (gside != sside) or (set(gl) != set(sl)) or (set(gr) != set(sr))
                spat = spatial_tag(pr, gt, d)
                rows.append(
                    dict(
                        idx=idx0 + i,
                        name=name,
                        dice=d,
                        gt_cap=gt_cap,
                        gen=gen,
                        side_mismatch=side_mismatch,
                        spat=spat,
                        gt_area=int(gt.sum()),
                        pr_area=int(pr.sum()),
                        gt_side_img=mass_side(gt),
                        pr_side_img=mass_side(pr),
                        img=imgs[i],
                        gt=gt,
                        pr=pr,
                    )
                )
            idx0 += probs.shape[0]
            print(f"scored {idx0}/{len(ds)}", flush=True)

    # ---- gallery: worst2 / mid2 / best2 from first MAX_SCAN ----
    scan = rows[: min(MAX_SCAN_GALLERY, len(rows))]
    ranked = sorted(scan, key=lambda r: r["dice"])
    n = len(ranked)
    pick_idx = [0, 1, n // 2 - 1, n // 2, n - 2, n - 1]
    seen = set()
    picks = []
    for i in pick_idx:
        if 0 <= i < n and ranked[i]["idx"] not in seen:
            seen.add(ranked[i]["idx"])
            picks.append(ranked[i])

    gallery_paths = []
    for rank, r in enumerate(picks):
        tag = "worst" if rank < 2 else ("mid" if rank < 4 else "best")
        stem = Path(str(r["name"])).stem.replace("mask_", "")[:60]
        gt_u = upright(r["gt"].astype(bool))
        pr_u = upright(r["pr"].astype(bool))
        lines = [f"{stem}  Dice={r['dice']:.3f}"]
        lines += caption_lines("GT: ", r["gt_cap"])
        lines += caption_lines("GEN: ", r["gen"])
        lines.append(
            f"pixels GT={r['gt_area']} Pred={r['pr_area']}  "
            f"view_xhalf GT={mass_side(gt_u)} Pred={mass_side(pr_u)} (L=image-left)"
        )
        fn = OUT / f"{tag}_dice{r['dice']:.3f}_{stem}.png"
        make_panel_upright(r["img"], r["gt"], r["pr"], lines).save(fn)
        gallery_paths.append(fn)
        print(f"{tag:5s} dice={r['dice']:.3f} {stem}", flush=True)

    # drop old mismatched names then write gallery
    stack_gallery(gallery_paths, OUT / "sgseg_gallery.png")
    print("gallery", OUT / "sgseg_gallery.png", flush=True)

    # ---- failure panels: 8 worst ----
    bad = [r for r in rows if r["dice"] < 0.3]
    mid = [r for r in rows if 0.3 <= r["dice"] < 0.7]
    good = [r for r in rows if r["dice"] >= 0.7]
    print(
        f"n={len(rows)} dice<0.3:{len(bad)} mid:{len(mid)} good:{len(good)} "
        f"mean={np.mean([r['dice'] for r in rows]):.4f}",
        flush=True,
    )
    print("spatial among bad:", Counter(r["spat"] for r in bad), flush=True)

    # clear old fail_*.png
    for old in fail_out.glob("fail*.png"):
        old.unlink()

    worst = sorted(rows, key=lambda r: r["dice"])[:8]
    fail_paths = []
    for k, r in enumerate(worst):
        reason = r["spat"]
        if r["side_mismatch"]:
            reason += " | GEN!=GT text"
        stem = Path(str(r["name"])).stem[:55]
        gt_u = upright(r["gt"].astype(bool))
        pr_u = upright(r["pr"].astype(bool))
        lines = [f"{stem}  Dice={r['dice']:.3f}  [{reason}]"]
        lines += caption_lines("GT: ", r["gt_cap"])
        lines += caption_lines("GEN: ", r["gen"])
        lines.append(
            f"pixels GT={r['gt_area']} Pred={r['pr_area']}  "
            f"view_xhalf GT={mass_side(gt_u)} Pred={mass_side(pr_u)} (L=image-left)"
        )
        p = fail_out / f"fail{k+1}_dice{r['dice']:.3f}_{r['spat']}.png"
        make_panel_upright(r["img"], r["gt"], r["pr"], lines).save(p)
        fail_paths.append(p)
        print(f"fail{k+1} dice={r['dice']:.3f} spat={r['spat']}", flush=True)

    stack_gallery(fail_paths, fail_out / "failure_gallery.png")
    summary = {
        "n": len(rows),
        "mean_dice": float(np.mean([r["dice"] for r in rows])),
        "n_dice_lt_0.3": len(bad),
        "bad_spatial": dict(Counter(r["spat"] for r in bad)),
        "bad_gen_text_mismatch": int(sum(r["side_mismatch"] for r in bad)),
        "good_gen_text_mismatch": int(sum(r["side_mismatch"] for r in good)),
        "n_good": len(good),
        "orientation": "np.rot90(k=3) display upright",
        "text": "ASCII-only labels",
    }
    (fail_out / "failure_stats.json").write_text(json.dumps(summary, indent=2))
    print("wrote", fail_out / "failure_gallery.png", flush=True)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
