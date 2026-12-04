#!/usr/bin/env python3
"""Word + image attention heatmaps for LanGuideMedSeg (SGSeg Fig.2 / Fig.5 style).

Shows whether enhanced prompts (rich / sized / …) change what the model attends to.

Method
------
GuideDecoder cross-attn: vision queries × text keys (after ``text_project``).
We average attention over heads & spatial queries, then **back-project** the
compressed text keys (Conv1d 24→L) onto the original 24 BERT tokens via the
Conv1d weights — so bars align with readable words.

Also writes a spatial map (attn averaged over text keys) like Fig.5.

Example
-------
  python scripts/viz_prompt_attention.py \\
    --ckpt save_model/base_best.ckpt \\
    --prompts gt,classic,rich,sized \\
    --images mask_covid_1.png \\
    --device cpu --out outputs/samples/prompt_attention
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _patch_guide_decoder_capture():
    """Monkey-patch GuideDecoderLayer to stash last cross-attn weights + conv."""
    import torch
    import torch.nn as nn
    from utils import layers as L

    if getattr(L.GuideDecoderLayer, "_attn_capture_patched", False):
        return

    _orig = L.GuideDecoderLayer.forward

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
        # need_weights=True → avg over heads: [B, N_q, L_k]
        vis2, attn = self.cross_attn(
            query=q, key=k, value=txt_proj, need_weights=True, average_attn_weights=True
        )
        vis2 = self.cross_attn_norm(vis2)
        vis = vis + self.scale * vis2

        # stash for viz (no grad)
        conv = self.text_project[0]  # Conv1d(24 → L_out)
        self._last_attn = attn.detach()  # [B, Nq, Lk]
        self._last_conv_w = conv.weight.detach()  # [L_out, 24, 1]
        self._last_spatial = int(round(vis.shape[1] ** 0.5))
        return vis

    L.GuideDecoderLayer.forward = forward
    L.GuideDecoderLayer._attn_capture_patched = True


def _tokens_for_prompt(tokenizer, prompt: str, max_length: int = 24) -> Tuple[List[str], dict]:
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
    return tokens, {
        "input_ids": tok["input_ids"],
        "attention_mask": tok["attention_mask"],
    }


def _backproject_token_importance(attn_b: np.ndarray, conv_w: np.ndarray) -> np.ndarray:
    """attn_b: [Nq, Lk], conv_w: [Lk, 24, 1] → importance over 24 BERT slots."""
    # mean over spatial queries
    key_imp = attn_b.mean(axis=0)  # [Lk]
    w = np.abs(conv_w.squeeze(-1))  # [Lk, 24]
    # soft mix: which original tokens feed each key
    w_norm = w / (w.sum(axis=1, keepdims=True) + 1e-8)
    orig = key_imp @ w_norm  # [24]
    # normalize to [0,1] for color
    orig = orig - orig.min()
    if orig.max() > 0:
        orig = orig / orig.max()
    return orig.astype(np.float32)


def _spatial_map(attn_b: np.ndarray, hw: int, key_weights=None) -> np.ndarray:
    """attn_b [Nq, Lk] → [H,W]. Weight keys (default: key mass); never mean over K.

    Mean-over-keys is ~constant per query (softmax rows sum to 1) and only
    yields noise after min-max. Also transpose to upright CXR axes.
    """
    import numpy as np

    nq = attn_b.shape[0]
    if key_weights is None:
        w = attn_b.mean(axis=0).astype(np.float64)
    else:
        w = np.asarray(key_weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != attn_b.shape[1]:
            w = attn_b.mean(axis=0).astype(np.float64)
    w = np.maximum(w, 0.0)
    w = w / (w.sum() + 1e-8)
    sm = attn_b.astype(np.float64) @ w
    side = int(hw) if hw * hw == nq else int(round(nq ** 0.5))
    sm = sm[: side * side].reshape(side, side)
    return np.ascontiguousarray(sm.T)


def _draw_word_bars(ax, tokens: List[str], scores: np.ndarray, title: str, mask: Optional[np.ndarray] = None):
    # drop pure padding for display but keep alignment via mask
    show_idx = [i for i, t in enumerate(tokens) if t not in ("[PAD]",)]
    if mask is not None:
        show_idx = [i for i in show_idx if mask[i] > 0.5]
    labs = [tokens[i].replace("##", "") for i in show_idx]
    vals = [float(scores[i]) for i in show_idx]
    colors = plt_colormap(vals)
    ax.barh(range(len(labs)), vals, color=colors)
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels(labs, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("token importance (normed)", fontsize=7)


def plt_colormap(vals: List[float]):
    import matplotlib.pyplot as plt

    cmap = plt.cm.Reds
    return [cmap(0.25 + 0.75 * v) for v in vals]


def _overlay_attn(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    import matplotlib.pyplot as plt
    from PIL import Image

    h, w = rgb.shape[:2]
    heat_r = np.array(
        Image.fromarray((heat * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    ).astype(np.float32) / 255.0
    heat_r = (heat_r - heat_r.min()) / (heat_r.max() - heat_r.min() + 1e-8)
    cmap = plt.cm.jet(heat_r)[..., :3]  # RGB float 0-1
    out = (1 - alpha) * (rgb.astype(np.float32) / 255.0) + alpha * cmap
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="./config/training.yaml")
    ap.add_argument("--ckpt", default="./save_model/base_best.ckpt")
    ap.add_argument(
        "--enriched-csv",
        default="./data/qata_prompt_enriched/test.csv",
        help="wide CSV with Description / Description_mask_* columns",
    )
    ap.add_argument(
        "--prompts",
        default="gt,classic,rich,sized",
        help="comma list: gt|classic|rich|sized|ssl or column name",
    )
    ap.add_argument("--images", default="", help="comma image names; empty → first N from csv")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--device", default="cpu", help="cpu recommended while other trains use GPU")
    ap.add_argument("--out", default="./outputs/samples/prompt_attention")
    ap.add_argument(
        "--decoder",
        default="all",
        choices=["decoder16", "decoder8", "decoder4", "all"],
        help="which GuideDecoder cross-attn to plot (all → mean of three)",
    )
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

    _patch_guide_decoder_capture()

    cfg = config.load_cfg_from_cfg_file(args.config)
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    class _A:
        pass

    a = _A()
    a.bert_type = cfg.bert_type
    a.vision_type = cfg.vision_type
    a.project_dim = cfg.project_dim
    a.lr = getattr(cfg, "lr", 3e-4)

    print(f"Loading {args.ckpt} on {device}", flush=True)
    model = LanGuideMedSegWrapper(a)
    blob = torch.load(args.ckpt, map_location="cpu")
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(cfg.bert_type, trust_remote_code=True)

    # image pool from official test set (for tensors / GT)
    ds = QaTa(
        csv_path=cfg.test_csv_path,
        root_path=cfg.test_root_path,
        tokenizer=cfg.bert_type,
        image_size=cfg.image_size,
        mode="test",
    )
    name_to_idx = {n: i for i, n in enumerate(ds.image_list)}

    enriched = pd.read_csv(args.enriched_csv)
    if "Image" not in enriched.columns:
        raise SystemExit("enriched csv needs Image column")
    enriched = enriched.set_index("Image", drop=False)

    col_map = {
        "gt": "Description",
        "original": "Description",
        "classic": "Description_mask_classic",
        "rich": "Description_mask_rich",
        "sized": "Description_mask_sized",
        "ssl": "Description_mask_ssl",
    }
    prompt_keys = [p.strip() for p in args.prompts.split(",") if p.strip()]

    if args.images.strip():
        names = [x.strip() for x in args.images.split(",") if x.strip()]
    else:
        # prefer rows that have rich+sized
        names = []
        for name in enriched.index.astype(str):
            if name in name_to_idx:
                names.append(name)
            if len(names) >= args.limit:
                break

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    decoder_mods = {
        "decoder16": model.model.decoder16.guide_layer,
        "decoder8": model.model.decoder8.guide_layer,
        "decoder4": model.model.decoder4.guide_layer,
    }

    def encode_on_device(enc):
        return {
            "input_ids": enc["input_ids"].to(device),
            "attention_mask": enc["attention_mask"].to(device),
        }

    @torch.no_grad()
    def run_one(image_t, prompt: str):
        tokens, enc = _tokens_for_prompt(tokenizer, prompt)
        pred = model([image_t.unsqueeze(0), encode_on_device(enc)])
        pred_m = (pred.squeeze().detach().cpu().numpy() > 0.5).astype(np.float32)

        token_scores = []
        spatial_maps = []
        for name, layer in decoder_mods.items():
            if args.decoder != "all" and name != args.decoder:
                continue
            attn = layer._last_attn[0].cpu().numpy()  # [Nq, Lk]
            conv_w = layer._last_conv_w.cpu().numpy()
            token_scores.append(_backproject_token_importance(attn, conv_w))
            spatial_maps.append(_spatial_map(attn, layer._last_spatial))
        tok_imp = np.mean(token_scores, axis=0)
        # upsample spatial maps to common 28x28 then mean
        from PIL import Image as PImage

        sp = []
        for m in spatial_maps:
            im = PImage.fromarray((m * 255).astype(np.uint8)).resize((28, 28), PImage.BILINEAR)
            arr = np.asarray(im).astype(np.float32) / 255.0
            sp.append(arr)
        spat = np.mean(sp, axis=0)
        spat = (spat - spat.min()) / (spat.max() - spat.min() + 1e-8)
        return tokens, tok_imp, spat, pred_m, enc["attention_mask"][0].numpy()

    for name in names[: args.limit]:
        if name not in name_to_idx:
            print(f"[skip] not in test set: {name}", flush=True)
            continue
        if name not in enriched.index:
            print(f"[skip] not in enriched csv: {name}", flush=True)
            continue

        idx = name_to_idx[name]
        (image_t, _), gt_t = ds[idx]
        image_t = image_t.to(device)
        gt = (gt_t.numpy() > 0.5).astype(np.float32).squeeze()
        row = enriched.loc[name]

        # load upright CXR
        img_path = Path(cfg.test_root_path) / "Images" / name.replace("mask_", "")
        rgb = np.asarray(Image.open(img_path).convert("RGB"))

        prompt_bundle = {}
        for key in prompt_keys:
            col = col_map.get(key, key)
            if col not in enriched.columns and key == "gt":
                # fall back to dataset caption
                text = ds.caption_list[idx]
            else:
                if col not in enriched.columns:
                    print(f"[warn] missing column {col} for {key}", flush=True)
                    continue
                text = str(row[col] or "").strip()
            if not text or text == "nan":
                continue
            prompt_bundle[key] = text

        if not prompt_bundle:
            continue

        n_p = len(prompt_bundle)
        fig_h = 2.8 + 1.6 * n_p
        fig = plt.figure(figsize=(14, fig_h))
        # top row: image | gt | (optional)
        ax0 = fig.add_subplot(n_p + 1, 3, 1)
        ax0.imshow(rgb)
        ax0.set_title("Image", fontsize=9)
        ax0.axis("off")
        ax1 = fig.add_subplot(n_p + 1, 3, 2)
        ax1.imshow(rgb)
        gt_r = np.array(Image.fromarray((gt * 255).astype(np.uint8)).resize(rgb.shape[1::-1], Image.NEAREST))
        # model/MONAI axes often transposed vs disk — try both; use higher dice vs disk gt later if needed
        mask_show = gt
        if mask_show.shape != rgb.shape[:2]:
            mask_show = np.array(
                Image.fromarray((mask_show * 255).astype(np.uint8)).resize(
                    (rgb.shape[1], rgb.shape[0]), Image.NEAREST
                )
            )
            mask_show = (mask_show > 127).astype(np.float32)
        overlay = rgb.copy().astype(np.float32)
        m = mask_show > 0.5
        overlay[m] = 0.55 * overlay[m] + 0.45 * np.array([0, 255, 0])
        ax1.imshow(overlay.astype(np.uint8))
        ax1.set_title("GT", fontsize=9)
        ax1.axis("off")
        ax2 = fig.add_subplot(n_p + 1, 3, 3)
        ax2.axis("off")
        ax2.set_title("prompt compare →", fontsize=9)

        row_i = 0
        for key, text in prompt_bundle.items():
            tokens, tok_imp, spat, pred_m, amask = run_one(image_t, text)
            row_i += 1
            # word bars
            axb = fig.add_subplot(n_p + 1, 3, row_i * 3 + 1)
            _draw_word_bars(axb, tokens, tok_imp, f"{key} · word attn", mask=amask)
            # attention on image
            axh = fig.add_subplot(n_p + 1, 3, row_i * 3 + 2)
            heat = _overlay_attn(rgb, spat)
            axh.imshow(heat)
            axh.set_title(f"{key} · image attn", fontsize=9)
            axh.axis("off")
            # pred
            axp = fig.add_subplot(n_p + 1, 3, row_i * 3 + 3)
            pm = pred_m
            if pm.shape != rgb.shape[:2]:
                # model tensor often H↔W vs disk
                pm_t = np.ascontiguousarray(pm.T)
                pm_img = np.array(
                    Image.fromarray((pm_t * 255).astype(np.uint8)).resize(
                        (rgb.shape[1], rgb.shape[0]), Image.NEAREST
                    )
                )
                pm = (pm_img > 127).astype(np.float32)
            po = rgb.copy().astype(np.float32)
            m = pm > 0.5
            po[m] = 0.55 * po[m] + 0.45 * np.array([255, 64, 64])
            axp.imshow(po.astype(np.uint8))
            axp.set_title(f"{key} · pred", fontsize=9)
            axp.axis("off")

            # top tokens for json
            ranked = sorted(
                [
                    (tokens[i], float(tok_imp[i]))
                    for i in range(len(tokens))
                    if tokens[i] not in ("[PAD]",) and amask[i] > 0.5
                ],
                key=lambda x: -x[1],
            )[:12]
            summary.append(
                {
                    "image": name,
                    "prompt_key": key,
                    "prompt": text,
                    "top_tokens": ranked,
                }
            )
            print(f"{name} | {key}: top={ranked[:5]}", flush=True)

        fig.suptitle(name, fontsize=10, y=1.0)
        fig.tight_layout()
        safe = name.replace("/", "_")[:80]
        fig_path = out_dir / f"{safe}_attn.png"
        fig.savefig(fig_path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {fig_path}", flush=True)

    meta_path = out_dir / "summary.json"
    meta_path.write_text(json.dumps({"ckpt": args.ckpt, "items": summary}, indent=2), encoding="utf-8")
    print(f"Wrote {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
