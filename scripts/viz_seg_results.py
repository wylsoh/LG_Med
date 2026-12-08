#!/usr/bin/env python3
"""Visualize QaTa hard-case segmentations with confidence heatmaps + metrics."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, font_manager
from matplotlib.colors import Normalize
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import utils.config as config
from engine.wrapper import LanGuideMedSegWrapper
from utils.dataset import QaTa

SEG_THR = 0.5


def setup_font():
    """Prefer CJK-capable font; fall back to DejaVu (English-safe)."""
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            print(f"[viz] font={name}", flush=True)
            return
    print("[viz] font=default", flush=True)


def to_rgb_u8(img_chw: torch.Tensor) -> np.ndarray:
    x = img_chw.detach().float().cpu().numpy()
    if x.shape[0] == 1:
        x = np.repeat(x, 3, axis=0)
    x = x.transpose(1, 2, 0)
    x = x - x.min()
    if x.max() > 0:
        x = x / x.max()
    return (x * 255).astype(np.uint8)


def rot90_cw(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3:
        return np.ascontiguousarray(np.rot90(arr, k=3, axes=(0, 1)))
    return np.ascontiguousarray(np.rot90(arr, k=3))


def dice(p, g):
    p = np.asarray(p).astype(bool)
    g = np.asarray(g).astype(bool)
    inter = (p & g).sum()
    s = p.sum() + g.sum()
    return float(2 * inter / s) if s else 1.0


def overlay(rgb, gt, pr):
    ov = rgb.astype(np.float32).copy()
    g = np.asarray(gt).astype(bool)
    p = np.asarray(pr).astype(bool)
    only_g, only_p, both = g & ~p, p & ~g, g & p
    ov[only_g] = 0.55 * ov[only_g] + 0.45 * np.array([0, 220, 0])
    ov[only_p] = 0.55 * ov[only_p] + 0.45 * np.array([240, 40, 40])
    ov[both] = 0.45 * ov[both] + 0.55 * np.array([255, 220, 0])
    return ov.clip(0, 255).astype(np.uint8)


def conf_heatmap_rgb(rgb_u8, soft, alpha=0.55, cmap_name="magma"):
    p = np.clip(np.asarray(soft, dtype=np.float32), 0.0, 1.0)
    rgba = cm.get_cmap(cmap_name)(Normalize(0.0, 1.0)(p))[..., :3]
    heat = (rgba * 255.0).astype(np.float32)
    base = rgb_u8.astype(np.float32)
    w = (alpha * p)[..., None]
    out = (1.0 - w) * base + w * heat
    return np.clip(out, 0, 255).astype(np.uint8)


def _mean_on(mask, soft):
    m = np.asarray(mask).astype(bool)
    if not m.any():
        return float("nan")
    return float(np.asarray(soft, dtype=np.float32)[m].mean())


def conf_metrics(soft, gt, thr=SEG_THR):
    soft = np.asarray(soft, dtype=np.float32)
    gt = np.asarray(gt) >= 0.5
    pred = soft >= thr
    tp, fp, fn = pred & gt, pred & ~gt, ~pred & gt
    amb = (soft >= 0.3) & (soft < thr)
    return {
        "dice": float(2 * tp.sum() / (pred.sum() + gt.sum() + 1e-8))
        if (pred.any() or gt.any())
        else 1.0,
        "mean_p_pred": _mean_on(pred, soft),
        "mean_p_gt": _mean_on(gt, soft),
        "mean_p_tp": _mean_on(tp, soft),
        "mean_p_fp": _mean_on(fp, soft),
        "mean_p_fn": _mean_on(fn, soft),
        "max_p": float(soft.max()) if soft.size else float("nan"),
        "frac_amb_0.3_0.5": float(amb.mean()),
        "n_pred": int(pred.sum()),
        "n_gt": int(gt.sum()),
        "n_fp": int(fp.sum()),
        "n_fn": int(fn.sum()),
    }


def _fmt(v):
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return "—"
    return f"{v:.2f}"


def conf_verdict(cm_):
    fp_p = cm_["mean_p_fp"]
    fn_p = cm_["mean_p_fn"]
    if cm_["n_fp"] > 0 and not np.isnan(fp_p) and fp_p >= 0.75:
        return "FP=high-conf wrong"
    if cm_["n_fp"] > 0 and not np.isnan(fp_p) and fp_p < 0.65:
        return "FP=near-threshold / unclear"
    if cm_["n_pred"] == 0 and cm_["n_gt"] > 0:
        return "no FG predicted (miss)"
    if cm_["n_fn"] > 0 and not np.isnan(fn_p) and fn_p < 0.25:
        return "FN=GT never high-prob"
    return "mixed / check heatmap"


def panels_from_sample(img_t, gt_np, soft):
    """Build display panels; soft is HxW probability map (pre-rotation)."""
    soft = np.asarray(soft, dtype=np.float32)
    rgb = rot90_cw(to_rgb_u8(img_t))
    gt_m = rot90_cw(np.asarray(gt_np) > 0.5)
    soft_r = rot90_cw(soft)
    pr_m = soft_r >= SEG_THR
    gt_rgb, pr_rgb = rgb.copy(), rgb.copy()
    gt_rgb[gt_m] = (0.4 * gt_rgb[gt_m] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
    pr_rgb[pr_m] = (0.4 * pr_rgb[pr_m] + 0.6 * np.array([255, 40, 40])).astype(np.uint8)
    heat = conf_heatmap_rgb(rgb, soft_r)
    ov = overlay(rgb, gt_m, pr_m)
    return rgb, gt_rgb, pr_rgb, heat, ov, gt_m, pr_m, soft_r


def load_model(cfg_path, ckpt_path, device):
    cfg = config.load_cfg_from_cfg_file(cfg_path)
    model = LanGuideMedSegWrapper(cfg)
    sd = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, cfg


@torch.no_grad()
def predict_soft(model, img_t, text, device):
    image = img_t.unsqueeze(0).to(device)
    textb = {k: v.unsqueeze(0).to(device) for k, v in text.items()}
    out = model([image, textb])
    pred = out[0] if isinstance(out, (tuple, list)) else out
    if pred.ndim == 4:
        pred = pred[:, 0]
    return pred[0].detach().float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="./config/training_stage4_loc.yaml")
    ap.add_argument("--ckpt", default="./save_model/stage4_loc_best.ckpt")
    ap.add_argument("--out", default="./experiments/seg_viz")
    ap.add_argument("--scan", type=int, default=256, help="how many test samples to rank")
    ap.add_argument("--hard-n", type=int, default=12, help="number of hardest cases to show")
    ap.add_argument("--hard-thresh", type=float, default=0.50, help="prefer Dice below this")
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()
    primary_tag = "stage4_loc"

    setup_font()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[viz] device={device} display=CW90 focus=hard+conf", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "indiv").mkdir(exist_ok=True)
    (out / "hard").mkdir(exist_ok=True)
    (out / "hard_per_sample").mkdir(exist_ok=True)

    model, cfg = load_model(args.config, args.ckpt, device)
    ds = QaTa(
        csv_path=cfg.test_csv_path,
        root_path=cfg.test_root_path,
        tokenizer=cfg.bert_type,
        image_size=cfg.image_size,
        mode="test",
        prompt_families="location",
        neg_sample_ratio=0.0,
    )
    ds.set_fixed_family("location")
    dl = DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=2, pin_memory=True)

    scores = []  # (dice, idx)
    seen = 0
    with torch.no_grad():
        for bi, batch in enumerate(dl):
            if seen >= args.scan:
                break
            x, y = batch
            image, text = x
            image = image.to(device, non_blocking=True)
            text = {k: v.to(device, non_blocking=True) for k, v in text.items()}
            y = y.to(device)
            pred = model([image, text])
            if isinstance(pred, (tuple, list)):
                pred = pred[0]
            if pred.ndim == 4:
                pred = pred[:, 0]
            if y.ndim == 4:
                y = y[:, 0]
            pr = (pred > SEG_THR).float()
            for i in range(image.shape[0]):
                if seen >= args.scan:
                    break
                d = dice(pr[i].cpu().numpy(), y[i].cpu().numpy())
                scores.append((d, seen))
                seen += 1
            if bi % 4 == 0:
                print(f"[viz] scanned {seen}/{args.scan}", flush=True)

    scores.sort(key=lambda t: t[0])  # ascending = hardest first
    below = [(d, i) for d, i in scores if d < args.hard_thresh]
    hard = below[: args.hard_n] if len(below) >= args.hard_n else scores[: args.hard_n]
    print(
        f"[viz] hard cases: n={len(hard)} dice_range=[{hard[0][0]:.3f}, {hard[-1][0]:.3f}] "
        f"(below {args.hard_thresh}: {len(below)})",
        flush=True,
    )

    others = [
        ("stage4", "./config/training_stage4.yaml", "./save_model/stage4_best.ckpt"),
        ("gran_loc", "./config/training_gran_loc.yaml", "./save_model/gran_loc_best.ckpt"),
    ]
    models = {primary_tag: model}
    for tag, cpath, kpath in others:
        if Path(kpath).exists() and Path(cpath).exists():
            models[tag], _ = load_model(cpath, kpath, device)

    # --- hard gallery: Input | GT | Pred | Conf | Overlay for primary ---
    cols = ["Input", "GT", "Pred", "Conf P(seg)", "Overlay"]
    fig, axes = plt.subplots(len(hard), 5, figsize=(14, 2.5 * len(hard)))
    if len(hard) == 1:
        axes = np.array([axes])
    for r, (d, gi) in enumerate(hard):
        (img_t, text), gt = ds[gi]
        gt_np = gt.numpy() if torch.is_tensor(gt) else np.asarray(gt)
        if gt_np.ndim == 3:
            gt_np = gt_np[0]
        soft = predict_soft(model, img_t, text, device)
        rgb, gt_rgb, pr_rgb, heat, ov, _, _, _ = panels_from_sample(img_t, gt_np, soft)
        cm_ = conf_metrics(soft, gt_np)
        for c, arr in enumerate([rgb, gt_rgb, pr_rgb, heat, ov]):
            axes[r, c].imshow(arr)
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(cols[c], fontsize=10)
        axes[r, 0].set_ylabel(
            f"Dice {d:.3f}\n#{gi}\nmP(pred) {_fmt(cm_['mean_p_pred'])}\n"
            f"mP(FP) {_fmt(cm_['mean_p_fp'])}",
            fontsize=7,
        )
    fig.suptitle(
        f"Hard cases · {primary_tag} + Conf heatmap · Yellow=TP Green=FN Red=FP · CW90\n"
        f"Conf = soft P(seg); meanP(pred/FP) show high-conf vs near-threshold mistakes",
        fontsize=11,
    )
    fig.tight_layout()
    gal = out / f"gallery_hard_{primary_tag}.png"
    fig.savefig(gal, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"wrote {gal}", flush=True)

    # --- hard compare: Input | GT | model overlays with Dice + meanP ---
    n_cols = 2 + len(models)
    hard_cmp = hard[: min(8, len(hard))]
    fig, axes = plt.subplots(len(hard_cmp), n_cols, figsize=(3.1 * n_cols, 3.2 * len(hard_cmp)))
    if len(hard_cmp) == 1:
        axes = np.array([axes])
    headers = ["Input", "GT"] + list(models.keys())
    for ri, (d0, gi) in enumerate(hard_cmp):
        (img_t, text), gt = ds[gi]
        gt_np = gt.numpy() if torch.is_tensor(gt) else np.asarray(gt)
        if gt_np.ndim == 3:
            gt_np = gt_np[0]
        rgb, gt_rgb, _, _, _, _, _, _ = panels_from_sample(
            img_t, gt_np, np.zeros_like(gt_np, dtype=np.float32)
        )
        axes[ri, 0].imshow(rgb)
        axes[ri, 0].axis("off")
        axes[ri, 0].set_ylabel(f"#{gi}\nDice* {d0:.3f}", fontsize=8)
        axes[ri, 1].imshow(gt_rgb)
        axes[ri, 1].axis("off")
        if ri == 0:
            for c, h in enumerate(headers):
                axes[ri, c].set_title(h, fontsize=10)
        for ci, (tag, m) in enumerate(models.items()):
            soft = predict_soft(m, img_t, text, device)
            cm_ = conf_metrics(soft, gt_np)
            _, _, _, _, ov, _, _, _ = panels_from_sample(img_t, gt_np, soft)
            ax = axes[ri, ci + 2]
            ax.imshow(ov)
            ax.axis("off")
            ax.text(
                0.5,
                -0.12,
                f"Dice {cm_['dice']:.3f}  mP(pred) {_fmt(cm_['mean_p_pred'])}\n"
                f"mP(FP/FN) {_fmt(cm_['mean_p_fp'])}/{_fmt(cm_['mean_p_fn'])}",
                transform=ax.transAxes,
                ha="center",
                fontsize=7,
            )
    fig.suptitle(
        "Hard cases compare · Overlay + conf metrics · Yellow=TP Green=FN Red=FP · CW90\n"
        f"(*Dice on left = {primary_tag} rank score; mP = mean soft P on region)",
        fontsize=11,
    )
    fig.tight_layout()
    cmp = out / f"compare_hard_{primary_tag}_vs_peers.png"
    fig.savefig(cmp, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"wrote {cmp}", flush=True)

    # individual hard: Input|GT|Pred|Conf|Overlay
    hard_meta = []
    for rank, (d, gi) in enumerate(hard):
        (img_t, text), gt = ds[gi]
        gt_np = gt.numpy() if torch.is_tensor(gt) else np.asarray(gt)
        if gt_np.ndim == 3:
            gt_np = gt_np[0]

        # multi-model hard_per_sample row (Input|GT|each model overlay+conf strip)
        softs = {tag: predict_soft(m, img_t, text, device) for tag, m in models.items()}
        cms = {tag: conf_metrics(softs[tag], gt_np) for tag in models}
        rgb, gt_rgb, _, _, _, _, _, _ = panels_from_sample(
            img_t, gt_np, softs[primary_tag]
        )

        n_model = len(models)
        fig, axes = plt.subplots(2, 2 + n_model, figsize=(3.0 * (2 + n_model), 6.2))
        # row0: Input | GT | overlay per model
        axes[0, 0].imshow(rgb)
        axes[0, 0].set_title("Input")
        axes[0, 0].axis("off")
        axes[0, 1].imshow(gt_rgb)
        axes[0, 1].set_title("GT")
        axes[0, 1].axis("off")
        for ci, tag in enumerate(models):
            _, _, _, _, ov, _, _, _ = panels_from_sample(img_t, gt_np, softs[tag])
            ax = axes[0, 2 + ci]
            ax.imshow(ov)
            cm_ = cms[tag]
            ax.set_title(
                f"{tag}\nDice {cm_['dice']:.3f}",
                fontsize=9,
            )
            ax.axis("off")
            ax.text(
                0.5,
                -0.06,
                f"mP(pred) {_fmt(cm_['mean_p_pred'])}  "
                f"mP(FP/FN) {_fmt(cm_['mean_p_fp'])}/{_fmt(cm_['mean_p_fn'])}",
                transform=ax.transAxes,
                ha="center",
                fontsize=7,
            )
        # row1: blank | blank | conf heatmap per model
        axes[1, 0].axis("off")
        axes[1, 1].axis("off")
        axes[1, 0].text(
            0.5,
            0.5,
            f"Hard #{rank+1:02d}  idx={gi}\n"
            f"rank Dice={d:.3f}\n"
            f"{conf_verdict(cms[primary_tag])}\n\n"
            f"Yellow=TP Green=FN Red=FP\n"
            f"Conf = soft P(seg)",
            ha="center",
            va="center",
            fontsize=9,
            transform=axes[1, 0].transAxes,
        )
        for ci, tag in enumerate(models):
            _, _, _, heat, _, _, _, _ = panels_from_sample(img_t, gt_np, softs[tag])
            ax = axes[1, 2 + ci]
            ax.imshow(heat)
            ax.set_title(f"{tag} Conf", fontsize=9)
            ax.axis("off")
            cm_ = cms[tag]
            ax.text(
                0.5,
                -0.06,
                f"maxP {_fmt(cm_['max_p'])}  amb {_fmt(cm_['frac_amb_0.3_0.5'])}",
                transform=ax.transAxes,
                ha="center",
                fontsize=7,
            )
        # hide unused bottom GT cell title area
        fig.suptitle(
            f"Hard #{rank+1:02d} idx={gi} ({primary_tag} rank Dice={d:.3f}) | CW90 | "
            f"Yellow=TP Green=FN Red=FP",
            fontsize=11,
        )
        fig.tight_layout()
        p = out / "hard_per_sample" / f"hard{rank+1:02d}_idx{gi}_dice{d:.3f}.png"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"wrote {p}", flush=True)

        # single-model detailed 5-panel
        soft = softs[primary_tag]
        cm_ = cms[primary_tag]
        rgb, gt_rgb, pr_rgb, heat, ov, _, _, _ = panels_from_sample(img_t, gt_np, soft)
        fig, ax = plt.subplots(1, 5, figsize=(14.5, 3.4))
        for i, (arr, title) in enumerate(
            zip([rgb, gt_rgb, pr_rgb, heat, ov], cols)
        ):
            ax[i].imshow(arr)
            ax[i].axis("off")
            ax[i].set_title(title, fontsize=10)
        sm = cm.ScalarMappable(norm=Normalize(0.0, 1.0), cmap="magma")
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax[3], fraction=0.046, pad=0.04)
        cb.set_label("P(seg)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        fig.suptitle(
            f"Hard #{rank+1}  Dice={cm_['dice']:.3f}  idx={gi}  {primary_tag}  |  "
            f"meanP(pred)={_fmt(cm_['mean_p_pred'])}  meanP(GT)={_fmt(cm_['mean_p_gt'])}  "
            f"meanP(TP/FP/FN)={_fmt(cm_['mean_p_tp'])}/{_fmt(cm_['mean_p_fp'])}/{_fmt(cm_['mean_p_fn'])}  "
            f"maxP={_fmt(cm_['max_p'])}  |  {conf_verdict(cm_)}",
            fontsize=9,
        )
        fig.tight_layout()
        p2 = out / "hard" / f"hard{rank+1:02d}_dice{d:.3f}_idx{gi}.png"
        fig.savefig(p2, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"wrote {p2}", flush=True)

        hard_meta.append(
            {
                "rank": rank + 1,
                "idx": gi,
                "dice": d,
                **{
                    k: (None if isinstance(v, float) and np.isnan(v) else v)
                    for k, v in cm_.items()
                },
                "verdict": conf_verdict(cm_),
                "per_model": {
                    tag: {
                        k: (None if isinstance(v, float) and np.isnan(v) else v)
                        for k, v in cms[tag].items()
                    }
                    for tag in models
                },
            }
        )

    meta = {
        "focus": "hard+conf",
        "n_scanned": len(scores),
        "hard_n": len(hard),
        "hard_thresh": args.hard_thresh,
        "seg_thr": SEG_THR,
        "hard_dice_min": hard[0][0],
        "hard_dice_max": hard[-1][0],
        "n_below_thresh": len(below),
        "hard_indices": hard_meta,
        "gallery_hard": str(gal),
        "compare_hard": str(cmp),
        "display_rotation": "CW90",
        "ckpt": args.ckpt,
        "metrics_note": (
            "mean_p_pred/gt/tp/fp/fn = mean soft P(seg) on that region; "
            "frac_amb_0.3_0.5 = fraction of pixels with 0.3≤P<0.5 (near threshold, not taken); "
            "high mean_p_fp ⇒ confident false positive; low mean_p_fp ⇒ barely-over-threshold noise"
        ),
    }
    (out / "meta_hard.json").write_text(json.dumps(meta, indent=2))
    import shutil

    shutil.copy(cmp, out / "compare_models_hard.png")
    print(json.dumps({k: meta[k] for k in meta if k != "hard_indices"}, indent=2), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
