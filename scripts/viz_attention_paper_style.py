#!/usr/bin/env python3
"""Paper-style figures matching SGSeg (MICCAI 2024) Fig.2 / Fig.5.

Fig.2 — word importance (paper §2.3):
  Importance ≈ product of cross-attn query·key, averaged over spatial queries,
  then back-projected from compressed text keys → 24 BERT tokens.
  Layout: score on top, colored cell, token below.

Fig.5 — attention over the image (paper §4.3):
  Panel order: Image | GT | Attention map | Attention on image.
  The published Fig.5 highlights **lesions** (aligned with GT). Raw
  cross-attn averaged over text keys cannot do that (near-constant).
  Default ``--fig5-mode pred`` uses the model's soft segmentation map
  (standard way to reproduce that lesion-focused look on LanGuide/SGSeg).
  ``gradcam`` = Grad-CAM on pre-head decoder features; ``cross`` = location-
  weighted cross-attn (interpretability, not paper look).

Example
-------
  python scripts/viz_attention_paper_style.py \\
    --ckpt save_model/rich_pct100_best.ckpt \\
    --prompt-key gt,rich \\
    --fig5-mode pred \\
    --images mask_sub-S08097_ses-E17492_run-1_bp-chest_vp-ap_dx.png \\
    --device cpu --out outputs/samples/paper_attn/rich_pct100
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _patch_capture():
    """Stash cross-attn q/k/weights + text_project conv for Fig.2 / optional Fig.5."""
    import torch
    from utils import layers as L

    if getattr(L.GuideDecoderLayer, "_paper_attn_patched", False):
        return

    def forward(self, x, txt):
        txt_proj = self.text_project(txt)

        vis2 = self.norm1(x)
        q = k = self.vis_pos(vis2)
        vis2 = self.self_attn(q, k, value=vis2)[0]
        vis2 = self.self_attn_norm(vis2)
        vis = x + vis2

        vis2 = self.norm2(vis)
        q = self.vis_pos(vis2)
        k = self.txt_pos(txt_proj)
        vis2, attn = self.cross_attn(
            query=q, key=k, value=txt_proj, need_weights=True, average_attn_weights=True
        )
        vis2 = self.cross_attn_norm(vis2)
        vis = vis + self.scale * vis2

        # Paper Fig.2: word importance from q·k (energy), not softmax row-mean alone
        scale = float(q.shape[-1]) ** 0.5
        energy = torch.matmul(q, k.transpose(-1, -2)) / scale  # [B, Nq, Lk]
        self._last_qk_energy = energy.detach()
        self._last_attn = attn.detach()
        self._last_conv_w = self.text_project[0].weight.detach()
        self._last_nq = int(vis.shape[1])
        self._last_q = q.detach()
        self._last_k = k.detach()
        return vis

    L.GuideDecoderLayer.forward = forward
    L.GuideDecoderLayer._paper_attn_patched = True


def _encode(tokenizer, prompt: str, device: str, max_length: int = 24):
    tok = tokenizer.encode_plus(
        prompt,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    ids = tok["input_ids"][0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(ids)
    enc = {
        "input_ids": tok["input_ids"].to(device),
        "attention_mask": tok["attention_mask"].to(device),
    }
    return tokens, enc, tok["attention_mask"][0].numpy()


def _token_importance_qk(energy: np.ndarray, conv_w: np.ndarray) -> np.ndarray:
    """Fig.2: mean_q (q·k) over spatial queries → Lk, back-project to 24 tokens."""
    # energy: [Nq, Lk]
    key_imp = energy.mean(axis=0).astype(np.float64)
    key_imp = key_imp - key_imp.min()
    if key_imp.max() > 0:
        key_imp = key_imp / key_imp.max()
    w = np.abs(conv_w.squeeze(-1)).astype(np.float64)  # [Lk, 24]
    w = w / (w.sum(axis=1, keepdims=True) + 1e-8)
    s = key_imp @ w
    s = s - s.min()
    if s.max() > 0:
        s = s / s.max()
    return s.astype(np.float32)


def _resize_mask(m: np.ndarray, hw: Tuple[int, int], nearest=True) -> np.ndarray:
    from PIL import Image

    h, w = hw
    im = Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8))
    im = im.resize((w, h), Image.NEAREST if nearest else Image.BILINEAR)
    return np.asarray(im).astype(np.float32) / 255.0


def _pred_to_disk(mask: np.ndarray, disk_hw: Tuple[int, int]) -> np.ndarray:
    """Model/MONAI spatial axes → upright disk CXR."""
    h, w = disk_hw
    m = _resize_mask(mask, (w, h), nearest=True)
    return np.ascontiguousarray(m.T)


def _heat_to_disk(heat: np.ndarray, disk_hw: Tuple[int, int], *, blur: float = 0.0) -> np.ndarray:
    """Soft map in model axes → upright disk, optional blur, [0,1]."""
    from scipy.ndimage import gaussian_filter

    h, w = disk_hw
    m = _resize_mask(np.clip(heat, 0, 1), (w, h), nearest=False)
    m = np.ascontiguousarray(m.T)
    if blur > 0:
        m = gaussian_filter(m, sigma=blur)
    m = m - m.min()
    if m.max() > 0:
        m = m / m.max()
    return m.astype(np.float32)


def _draw_fig2_word_strip(ax, tokens, scores, amask, title: str):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib import cm

    idx = [i for i in range(len(tokens)) if amask[i] > 0.5 and tokens[i] != "[PAD]"]
    labs = [tokens[i].replace("##", "") for i in idx]
    vals = np.array([float(scores[i]) for i in idx], dtype=np.float32)
    n = len(labs)
    if n == 0:
        ax.axis("off")
        return

    norm = Normalize(vmin=0.0, vmax=1.0)
    cmap = cm.get_cmap("YlOrRd")
    ax.set_xlim(0, n)
    ax.set_ylim(0, 1.35)
    ax.set_axis_off()
    ax.set_title(title, fontsize=10, loc="left", pad=8)

    for i, (lab, v) in enumerate(zip(labs, vals)):
        color = cmap(norm(v))
        ax.add_patch(
            plt.Rectangle((i, 0.35), 1.0, 0.45, facecolor=color, edgecolor="white", linewidth=0.8)
        )
        ax.text(i + 0.5, 1.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + 0.5, 0.15, lab, ha="center", va="center", fontsize=8)


def _fig5_panel(rgb, gt_disk, attn_disk, out_path, title: str):
    """Fig.5: Image | GT | Attention | Overlay (attn already on disk axes)."""
    import matplotlib.pyplot as plt

    attn = np.clip(attn_disk, 0, 1)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    axes[0].imshow(rgb)
    axes[0].set_title("Image", fontsize=10)
    axes[1].imshow(gt_disk, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground truth", fontsize=10)
    axes[2].imshow(attn, cmap="jet", vmin=0, vmax=1)
    axes[2].set_title("Attention map", fontsize=10)
    cmap = plt.cm.jet(attn)[..., :3]
    overlay = 0.55 * (rgb.astype(np.float32) / 255.0) + 0.45 * cmap
    axes[3].imshow(np.clip(overlay, 0, 1))
    axes[3].set_title("Attention on image", fontsize=10)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=9, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _gradcam_os4(model, image_t, enc, device: str) -> np.ndarray:
    """Grad-CAM on LanGuide os4 (pre-SubpixelUpsample) w.r.t. mean lesion logit."""
    import torch
    from einops import rearrange

    m = model.model
    acts = {}
    grads = {}

    def fwd_hook(_m, _i, o):
        acts["os4"] = o

    def bwd_hook(_m, _gi, go):
        grads["os4"] = go[0]

    # decoder4 returns token sequence; rearrange happens in LanGuideMedSeg.forward
    # Hook the tensor after rearrange by wrapping forward path manually.
    image = image_t.unsqueeze(0)
    if image.shape[1] == 1:
        image = image.repeat(1, 3, 1, 1)
    image = image.to(device)

    image_output = m.encoder(image)
    image_features = image_output["feature"]
    text_output = m.text_encoder(enc["input_ids"], enc["attention_mask"])
    text_embeds = text_output["feature"]

    if len(image_features[0].shape) == 4:
        image_features = image_features[1:]
        image_features = [rearrange(item, "b c h w -> b (h w) c") for item in image_features]

    os32 = image_features[3]
    os16 = m.decoder16(os32, image_features[2], text_embeds[-1])
    os8 = m.decoder8(os16, image_features[1], text_embeds[-1])
    os4_tok = m.decoder4(os8, image_features[0], text_embeds[-1])
    os4 = rearrange(os4_tok, "B (H W) C -> B C H W", H=m.spatial_dim[-1], W=m.spatial_dim[-1])
    os4 = os4.detach().requires_grad_(True)

    os1 = m.decoder1(os4)
    logits = m.out(os1)  # pre-sigmoid
    # Target: push positive lesion evidence
    score = torch.sigmoid(logits).mean()
    score.backward()

    g = os4.grad  # [1,C,H,W]
    if g is None:
        return np.zeros((m.spatial_dim[-1], m.spatial_dim[-1]), np.float32)
    w = g.mean(dim=(2, 3), keepdim=True)  # [1,C,1,1]
    cam = (w * os4).sum(1).relu().squeeze(0)  # [H,W]
    cam = cam.detach().cpu().numpy()
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam.astype(np.float32)


def _cross_spatial(attn: np.ndarray, energy: np.ndarray) -> np.ndarray:
    """Location-ish map: spatial queries weighted by q·k mass (not softmax-mean)."""
    w = energy.mean(axis=0).astype(np.float64)
    w = w - w.min()
    if w.max() > 0:
        w = w / w.max()
    if w.size >= 3:
        thr = np.quantile(w, 0.55)
        w = np.where(w >= thr, w, 0.0)
    if w.sum() <= 0:
        w = np.ones_like(w)
    w = w / (w.sum() + 1e-8)
    sm = attn.astype(np.float64) @ w
    side = int(round(sm.shape[0] ** 0.5))
    return sm[: side * side].reshape(side, side).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="./config/training.yaml")
    ap.add_argument("--ckpt", default="./save_model/rich_pct100_best.ckpt")
    ap.add_argument("--enriched-csv", default="./data/qata_prompt_enriched/test.csv")
    ap.add_argument("--prompt-key", default="gt,rich")
    ap.add_argument(
        "--fig5-mode",
        default="pred",
        choices=["pred", "gradcam", "cross"],
        help="pred=soft mask (paper Fig.5 look); gradcam; cross=q·k spatial",
    )
    ap.add_argument("--images", default="")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="./outputs/samples/paper_attn")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.chdir(root)

    import torch
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from transformers import AutoTokenizer

    import utils.config as config
    from engine.wrapper import LanGuideMedSegWrapper
    from utils.dataset import QaTa

    _patch_capture()

    cfg = config.load_cfg_from_cfg_file(args.config)
    device = args.device if (not args.device.startswith("cuda") or torch.cuda.is_available()) else "cpu"

    class _A:
        pass

    a = _A()
    a.bert_type = cfg.bert_type
    a.vision_type = cfg.vision_type
    a.project_dim = cfg.project_dim
    a.lr = getattr(cfg, "lr", 3e-4)

    print(f"Loading {args.ckpt} on {device} | fig5_mode={args.fig5_mode}", flush=True)
    model = LanGuideMedSegWrapper(a)
    blob = torch.load(args.ckpt, map_location="cpu")
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(cfg.bert_type, trust_remote_code=True)

    ds = QaTa(
        csv_path=cfg.test_csv_path,
        root_path=cfg.test_root_path,
        tokenizer=cfg.bert_type,
        image_size=cfg.image_size,
        mode="test",
    )
    name_to_idx = {n: i for i, n in enumerate(ds.image_list)}
    enriched = pd.read_csv(args.enriched_csv).set_index("Image", drop=False)

    col_map = {
        "gt": "Description",
        "original": "Description",
        "classic": "Description_mask_classic",
        "rich": "Description_mask_rich",
        "sized": "Description_mask_sized",
    }
    prompt_keys = [k.strip() for k in args.prompt_key.split(",") if k.strip()]

    if args.images.strip():
        names = [x.strip() for x in args.images.split(",") if x.strip()]
    else:
        names = []
        for name in enriched.index.astype(str):
            if name in name_to_idx:
                names.append(name)
            if len(names) >= args.limit:
                break

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    layers = [
        model.model.decoder16.guide_layer,
        model.model.decoder8.guide_layer,
        model.model.decoder4.guide_layer,
    ]

    def forward_collect(image_t, prompt: str):
        tokens, enc, amask = _encode(tokenizer, prompt, device)
        with torch.no_grad():
            pred = model([image_t.unsqueeze(0), enc])
        pred_np = pred.squeeze().detach().cpu().numpy().astype(np.float32)

        # Fig.2 from finest decoder's q·k (decoder4), average with mid if useful
        tok_list = []
        cross_maps = []
        for layer in layers:
            energy = layer._last_qk_energy[0].cpu().numpy()
            conv_w = layer._last_conv_w.cpu().numpy()
            attn = layer._last_attn[0].cpu().numpy()
            tok_list.append(_token_importance_qk(energy, conv_w))
            cross_maps.append(_cross_spatial(attn, energy))
        tok = np.mean(tok_list, axis=0).astype(np.float32)

        if args.fig5_mode == "pred":
            heat_model = pred_np
        elif args.fig5_mode == "gradcam":
            heat_model = _gradcam_os4(model, image_t, enc, device)
        else:
            heat_model = cross_maps[-1]
            heat_model = heat_model - heat_model.min()
            if heat_model.max() > 0:
                heat_model = heat_model / heat_model.max()

        return tokens, tok, heat_model, amask, pred_np

    meta = []
    for name in names[: args.limit]:
        if name not in name_to_idx or name not in enriched.index:
            print(f"[skip] {name}", flush=True)
            continue
        idx = name_to_idx[name]
        (image_t, _), gt_t = ds[idx]
        image_t = image_t.to(device)
        gt = (gt_t.numpy() > 0.5).astype(np.float32).squeeze()

        img_path = Path(cfg.test_root_path) / "Images" / name.replace("mask_", "")
        rgb = np.asarray(Image.open(img_path).convert("RGB"))
        gt_disk = _pred_to_disk(gt, rgb.shape[:2])

        row = enriched.loc[name]
        for key in prompt_keys:
            col = col_map.get(key, key)
            if key in ("gt", "original"):
                text = (
                    str(row["Description"])
                    if "Description" in enriched.columns
                    else ds.caption_list[idx]
                )
            else:
                if col not in enriched.columns:
                    print(f"[warn] no column {col}", flush=True)
                    continue
                text = str(row[col] or "").strip()
            if not text or text == "nan":
                continue

            tokens, scores, heat_model, amask, _pred = forward_collect(image_t, text)
            # Soft blur so jet looks like paper heatmaps (not a hard red mask).
            if args.fig5_mode == "pred":
                blur = max(rgb.shape[0], rgb.shape[1]) / 90.0
            else:
                blur = max(rgb.shape[0], rgb.shape[1]) / 160.0
            attn_disk = _heat_to_disk(heat_model, rgb.shape[:2], blur=blur)

            safe = name.replace("/", "_")[:70]
            stem = f"{safe}__{key}"

            fig, ax = plt.subplots(figsize=(max(11, 0.62 * float(amask.sum())), 1.8))
            _draw_fig2_word_strip(
                ax,
                tokens,
                scores,
                amask,
                title=f"Illustration of word importance · {key}",
            )
            fig.text(0.01, 0.02, text[:140], fontsize=8, ha="left", va="bottom", wrap=True)
            fig2_path = out_dir / f"{stem}_fig2_words.png"
            fig.savefig(fig2_path, dpi=180, bbox_inches="tight")
            plt.close(fig)

            fig5_path = out_dir / f"{stem}_fig5_image.png"
            _fig5_panel(
                rgb,
                gt_disk,
                attn_disk,
                fig5_path,
                title=f"Fig.5 · {key} · {args.fig5_mode} · {name}",
            )

            ranked = sorted(
                [
                    (tokens[i].replace("##", ""), float(scores[i]))
                    for i in range(len(tokens))
                    if amask[i] > 0.5 and tokens[i] != "[PAD]"
                ],
                key=lambda x: -x[1],
            )
            meta.append(
                {
                    "image": name,
                    "prompt_key": key,
                    "prompt": text,
                    "fig5_mode": args.fig5_mode,
                    "fig2": str(fig2_path),
                    "fig5": str(fig5_path),
                    "top_tokens": ranked[:10],
                }
            )
            print(
                f"Wrote {fig2_path.name} | {fig5_path.name} | mode={args.fig5_mode} | top={ranked[:5]}",
                flush=True,
            )

    (out_dir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Done → {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
