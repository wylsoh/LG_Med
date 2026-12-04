#!/usr/bin/env python3
"""SGSeg Fig.4-style conceptual visualization: zone boxes ↔ text keywords.

For each sample draws:
  Image | Fields Seg+boxes | Bands Seg+boxes | Fields text tags | Bands text tags

Field keywords: upper / middle / lower  (original QaTa)
Band keywords:  inner / central / outer (converted from fields via mask)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from PIL import Image


# Distinct colors per tag index (Fig.4 uses red/blue rows; we color by box id)
TAG_COLORS = [
    "#e41a1c",
    "#377eb8",
    "#4daf4a",
    "#984ea3",
    "#ff7f00",
    "#a65628",
]


def _load_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def _overlay_mask(gray: np.ndarray, mask: np.ndarray, color=(1.0, 0.2, 0.2), alpha=0.45):
    g = gray.astype(np.float32)
    if g.max() > 1.5:
        g = g / 255.0
    m = (mask > 0.5).astype(np.float32)
    rgb = np.stack([g, g, g], axis=-1)
    for c in range(3):
        rgb[..., c] = np.clip(rgb[..., c] * (1 - alpha * m) + color[c] * alpha * m, 0, 1)
    return rgb


def _draw_boxes(ax, boxes: Sequence[Dict], colors: Sequence[str]):
    for i, b in enumerate(boxes):
        x0, y0, x1, y1 = b["bbox"]
        color = colors[i % len(colors)]
        ls = ":" if b.get("empty") else "-"
        rect = mpatches.Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            fill=False,
            edgecolor=color,
            linewidth=2.0,
            linestyle=ls,
        )
        ax.add_patch(rect)
        ax.text(
            x0 + 2,
            max(y0 - 4, 8),
            f"({i+1})",
            color="white",
            fontsize=9,
            fontweight="bold",
            bbox=dict(boxstyle="circle,pad=0.15", fc=color, ec="none", alpha=0.95),
        )


def _tagged_text(ax, prompt: str, boxes: Sequence[Dict], colors: Sequence[str], title: str):
    """Render prompt with keyword↔box index legend (Fig.4 text columns)."""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=11, pad=6)

    # wrap prompt manually for readability
    import textwrap

    wrapped = "\n".join(textwrap.wrap(str(prompt), width=42))
    ax.text(0.02, 0.98, wrapped, fontsize=8.5, va="top", family="DejaVu Sans", linespacing=1.25)

    y = 0.52
    for i, b in enumerate(boxes):
        color = colors[i % len(colors)]
        ax.text(
            0.02,
            y,
            f"({i+1}) {b['keyword']} → {b['zone']}",
            fontsize=9,
            color=color,
            fontweight="bold",
            va="top",
            family="DejaVu Sans",
        )
        y -= 0.09
        if y < 0.02:
            break
    if not boxes:
        ax.text(0.02, 0.4, "(no boxes)", fontsize=9, color="#666")


def render_sample(
    image: np.ndarray,
    mask: np.ndarray,
    prompt_fields: str,
    prompt_bands: str,
    boxes_f: List[Dict],
    boxes_b: List[Dict],
    out_path: Path,
    sample_id: str = "",
):
    # 2-row layout: top = image panels, bottom = text (avoids overlap)
    fig = plt.figure(figsize=(14, 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1.0], hspace=0.28, wspace=0.18)

    gray = image
    if gray.ndim == 3:
        gray = gray.mean(axis=-1)
    ov = _overlay_mask(gray, mask)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(gray, cmap="gray")
    ax0.set_title("Image")
    ax0.axis("off")

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(ov)
    _draw_boxes(ax1, boxes_f, TAG_COLORS)
    ax1.set_title("Seg · fields (U/M/L)")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(ov)
    _draw_boxes(ax2, boxes_b, TAG_COLORS)
    ax2.set_title("Seg · bands (I/C/O)")
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[1, 0:2])
    _tagged_text(ax3, prompt_fields, boxes_f, TAG_COLORS, "Text · fields  (box id ↔ keyword)")

    ax4 = fig.add_subplot(gs[1, 2])
    _tagged_text(ax4, prompt_bands, boxes_b, TAG_COLORS, "Text · bands  (box id ↔ keyword)")

    if sample_id:
        fig.suptitle(sample_id, fontsize=11, y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="./config/training.yaml")
    ap.add_argument("--split", choices=["test", "train"], default="test")
    ap.add_argument("--names", nargs="*", default=None, help="Image basenames to viz")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--out-dir", default="./outputs/samples/conceptual_zones")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import utils.config as config
    from agent_prompt.lung_zones import (
        conceptual_boxes_bands,
        conceptual_boxes_fields,
        convert_fields_prompt_to_bands,
        expand_all_location,
    )
    from agent_prompt.prompt_agent import compose_prompt
    from utils.text_slots import split_description

    cfg = config.load_cfg_from_cfg_file(args.config)
    csv_path = cfg.test_csv_path if args.split == "test" else cfg.train_csv_path
    data_root = cfg.test_root_path if args.split == "test" else cfg.train_root_path
    df = pd.read_csv(csv_path)

    if args.names:
        # allow partial match
        keys = [n.replace(".png", "") for n in args.names]
        mask_rows = df["Image"].astype(str).map(
            lambda x: any(k in x for k in keys)
        )
        df = df[mask_rows].copy()
    df = df.head(args.limit)

    out_dir = Path(args.out_dir)
    written = []
    for _, row in df.iterrows():
        name = str(row["Image"])
        desc = str(row["Description"])
        # QaTa: CSV Image is mask_*; CXR lives under Images/ without mask_
        img_name = name.replace("mask_", "", 1) if name.startswith("mask_") else name
        img_path = Path(data_root) / "Images" / img_name
        if not img_path.is_file():
            img_path = Path(data_root) / "Images" / name
        gt_path = Path(data_root) / "GTs" / name
        if not gt_path.is_file():
            print(f"[skip] missing gt {name}")
            continue
        if not img_path.is_file():
            print(f"[warn] missing image {img_path}, using GT as gray")
            img_path = gt_path
        image = _load_gray(img_path)
        mask = _load_gray(gt_path)
        # resize mask to image if needed
        if mask.shape != image.shape:
            mask = np.asarray(
                Image.fromarray(mask.astype(np.uint8)).resize(
                    (image.shape[1], image.shape[0]), Image.NEAREST
                ),
                dtype=np.float32,
            )

        info = convert_fields_prompt_to_bands(
            desc, mask, image=image, image_name=name, split=args.split
        )
        nature, quantity, loc = split_description(desc)
        boxes_f = conceptual_boxes_fields(mask, loc)
        # same style as fields: belt thirds → tight lesion CC boxes
        lung = info.get("lung")
        boxes_b = conceptual_boxes_bands(
            mask,
            loc,
            lung=lung if isinstance(lung, np.ndarray) else None,
            only_zones=list(info.get("band_zones") or []),
            tight=True,
        )

        stem = Path(name).stem
        out = out_dir / f"{stem}__conceptual.png"
        # Expand "all … lung" so keywords match boxes like SGSeg Fig.4.
        # Use full explicit band location (no 24-token truncation) so every box
        # keyword appears in the text panel — training CSV still uses fitted prompt.
        fields_text = compose_prompt(
            nature, quantity, expand_all_location(loc, mode="fields")
        )
        bands_loc = str(
            info.get("location_bands_explicit")
            or info.get("location_bands")
            or ""
        )
        bands_text = compose_prompt(nature, quantity, bands_loc)
        render_sample(
            image,
            mask,
            fields_text,
            bands_text,
            boxes_f,
            boxes_b,
            out,
            sample_id=stem,
        )
        written.append(str(out))
        print(f"wrote {out}")
        print(f"  fields: {fields_text}")
        print(f"  bands : {bands_text}")

    print(f"done n={len(written)} -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
