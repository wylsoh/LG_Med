"""Save prediction masks and GT comparison figures for evaluation."""

import os
import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _to_uint8_mask(mask):
    """mask: HxW bool/float/int -> uint8 {0,255}."""
    arr = np.asarray(mask).squeeze()
    if arr.dtype == np.bool_ or arr.max() <= 1:
        arr = (arr > 0.5).astype(np.uint8) * 255
    else:
        arr = (arr > 0).astype(np.uint8) * 255
    return arr


def _tensor_mask_to_pil_orient(mask):
    """
    Dataset/model spatial tensors are transposed vs PIL/matplotlib (H,W).
    Convert to upright display orientation to match the reloaded CXR image.
    """
    arr = np.asarray(mask).squeeze()
    if arr.ndim != 2:
        raise ValueError(f'expected 2D mask, got shape {arr.shape}')
    return arr.T


def _load_gray(path, size):
    img = Image.open(path).convert("L")
    if size is not None:
        img = img.resize((size[1], size[0]), Image.BILINEAR)
    return np.asarray(img)


def _overlay_rgb(gray, gt=None, pred=None, alpha=0.45):
    """Gray CXR with GT(green) / Pred(red) / overlap(yellow)."""
    base = np.stack([gray, gray, gray], axis=-1).astype(np.float32)
    out = base.copy()
    if gt is not None:
        g = gt > 127
        out[g] = (1 - alpha) * out[g] + alpha * np.array([0, 220, 0], dtype=np.float32)
    if pred is not None:
        p = pred > 127
        out[p] = (1 - alpha) * out[p] + alpha * np.array([220, 0, 0], dtype=np.float32)
        if gt is not None:
            both = g & p
            out[both] = (1 - alpha) * base[both] + alpha * np.array([220, 220, 0], dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def save_pred_mask(pred, save_path):
    """Save binary prediction mask as PNG."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    Image.fromarray(_to_uint8_mask(pred), mode="L").save(save_path)


def save_comparison(
    image_path,
    gt_mask,
    pred_mask,
    save_path,
    image_size=(224, 224),
    title=None,
):
    """
    Save 1x4 comparison: Original | GT | Pred | Overlay.
    Overlay: green=GT, red=Pred, yellow=overlap.
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    gray = _load_gray(image_path, image_size)
    gt = _to_uint8_mask(gt_mask)
    pred = _to_uint8_mask(pred_mask)
    if gt.shape != gray.shape:
        gt = np.array(Image.fromarray(gt, mode="L").resize(gray.shape[::-1], Image.NEAREST))
    if pred.shape != gray.shape:
        pred = np.array(Image.fromarray(pred, mode="L").resize(gray.shape[::-1], Image.NEAREST))

    overlay = _overlay_rgb(gray, gt=gt, pred=pred)

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), dpi=150)
    panels = [
        (gray, "Image", "gray"),
        (gt, "GT", "gray"),
        (pred, "Pred", "gray"),
        (overlay, "Overlay (G=GT / R=Pred)", None),
    ]
    for ax, (im, label, cmap) in zip(axes, panels):
        if cmap:
            ax.imshow(im, cmap=cmap, vmin=0, vmax=255)
        else:
            ax.imshow(im)
        ax.set_title(label, fontsize=10)
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=9, y=1.02)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def save_eval_visuals(
    image_path,
    gt_mask,
    pred_mask,
    out_dir,
    stem,
    image_size=(224, 224),
    caption=None,
):
    """
    Write:
      out_dir/preds/{stem}_pred.png
      out_dir/comparisons/{stem}_compare.png
    """
    pred_dir = os.path.join(out_dir, "preds")
    cmp_dir = os.path.join(out_dir, "comparisons")
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(cmp_dir, exist_ok=True)

    # Align tensor masks to PIL image orientation (upright)
    gt_disp = _tensor_mask_to_pil_orient(gt_mask)
    pred_disp = _tensor_mask_to_pil_orient(pred_mask)

    save_pred_mask(pred_disp, os.path.join(pred_dir, f"{stem}_pred.png"))
    save_comparison(
        image_path=image_path,
        gt_mask=gt_disp,
        pred_mask=pred_disp,
        save_path=os.path.join(cmp_dir, f"{stem}_compare.png"),
        image_size=tuple(image_size),
        title=caption,
    )
