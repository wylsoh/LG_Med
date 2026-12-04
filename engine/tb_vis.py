"""TensorBoard validation panels (upright CXR + masks)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def fix_hw(t: torch.Tensor) -> torch.Tensor:
    """MONAI/PILReader tensors are transposed vs upright disk CXR; fix for display."""
    if t.ndim < 2:
        return t
    return t.transpose(-1, -2).contiguous()


def to_display_rgb(image_bchw: torch.Tensor, *, upright: bool = True) -> torch.Tensor:
    """Normalize BCHW gray/multi-channel to B3HW in [0, 1] (upright CXR)."""
    x = image_bchw.detach().float().cpu()
    if upright:
        x = fix_hw(x)
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)
    elif x.shape[1] > 3:
        x = x[:, :3]
    flat = x.flatten(2)
    lo = flat.min(-1, keepdim=True).values
    hi = flat.max(-1, keepdim=True).values
    x = (x - lo.unsqueeze(-1)) / (hi - lo + 1e-6).unsqueeze(-1)
    return x.clamp(0, 1)


def mask_rgb(mask: torch.Tensor, color, *, upright: bool = True) -> torch.Tensor:
    """B1HW/BHW binary → B3HW tinted mask in [0, 1]."""
    m = mask.detach().float().cpu()
    if m.ndim == 3:
        m = m.unsqueeze(1)
    if upright:
        m = fix_hw(m)
    m = (m > 0.5).float()
    c = torch.tensor(color, dtype=torch.float32).view(1, 3, 1, 1)
    return m.repeat(1, 3, 1, 1) * c


def overlay(image_rgb: torch.Tensor, mask_rgb_t: torch.Tensor, alpha: float = 0.45) -> torch.Tensor:
    return (
        image_rgb * (1 - alpha * (mask_rgb_t.sum(1, keepdim=True) > 0).float())
        + mask_rgb_t * alpha
    ).clamp(0, 1)


def log_val_panel(module, batch, preds) -> None:
    """Log upright input CXR | GT | Pred | overlay for first val batch."""
    logger = module.logger
    if logger is None or not hasattr(logger, "experiment"):
        return
    experiment = logger.experiment
    if not hasattr(experiment, "add_image"):
        return

    x, y = batch
    image = x[0] if isinstance(x, (list, tuple)) else x
    n = min(module.val_vis_num, image.shape[0], preds.shape[0], y.shape[0])
    if n <= 0:
        return

    img = to_display_rgb(image[:n], upright=True)
    gt = mask_rgb(y[:n], (0.0, 0.85, 0.0), upright=True)
    pr = mask_rgb(preds[:n], (0.95, 0.15, 0.15), upright=True)
    ov_gt = overlay(img, gt, alpha=0.4)
    ov_both = overlay(ov_gt, pr, alpha=0.4)

    try:
        from torchvision.utils import make_grid
    except ImportError:
        make_grid = None

    rows = [img, gt, pr, ov_both]
    if make_grid is not None:
        panel = make_grid(torch.cat(rows, dim=0), nrow=n, padding=2)
        grid_in = make_grid(img, nrow=n, padding=2)
        grid_gt = make_grid(gt, nrow=n, padding=2)
        grid_pr = make_grid(pr, nrow=n, padding=2)
        grid_ov = make_grid(ov_both, nrow=n, padding=2)
    else:
        panel = torch.cat(
            [torch.cat([t[i] for i in range(n)], dim=2) for t in rows], dim=1
        )
        grid_in = torch.cat([img[i] for i in range(n)], dim=2)
        grid_gt = torch.cat([gt[i] for i in range(n)], dim=2)
        grid_pr = torch.cat([pr[i] for i in range(n)], dim=2)
        grid_ov = torch.cat([ov_both[i] for i in range(n)], dim=2)

    step = int(module.current_epoch)
    experiment.add_image("val/panel_input_gt_pred_overlay", panel, global_step=step)
    experiment.add_image("val/input_cxr", grid_in, global_step=step)
    experiment.add_image("val/gt_mask", grid_gt, global_step=step)
    experiment.add_image("val/pred_mask", grid_pr, global_step=step)
    experiment.add_image("val/overlay", grid_ov, global_step=step)


def log_stage_panel(module, batch, stages: dict) -> None:
    """TB panel: Input | GT | pred16 | pred8 | pred4 | final."""
    logger = module.logger
    if logger is None or not hasattr(logger, "experiment"):
        return
    experiment = logger.experiment
    if not hasattr(experiment, "add_image"):
        return
    x, y = batch
    image = x[0] if isinstance(x, (list, tuple)) else x
    final = stages.get("pred_final")
    if final is None:
        return
    n = min(module.val_vis_num, image.shape[0], y.shape[0], final.shape[0])
    if n <= 0:
        return

    img = to_display_rgb(image[:n], upright=True)
    gt = mask_rgb(y[:n], (0.0, 0.85, 0.0), upright=True)

    def _up_mask(p, color):
        p_up = F.interpolate(
            p[:n].float(), size=img.shape[-2:], mode="bilinear", align_corners=False
        )
        return mask_rgb(p_up, color, upright=True)

    rows = [img, gt]
    colors = {
        "pred16": (0.95, 0.55, 0.1),
        "pred8": (0.95, 0.35, 0.1),
        "pred4": (0.95, 0.2, 0.15),
    }
    for key in ("pred16", "pred8", "pred4"):
        if key in stages:
            rows.append(_up_mask(stages[key], colors[key]))
    rows.append(mask_rgb(final[:n], (0.95, 0.15, 0.15), upright=True))
    try:
        from torchvision.utils import make_grid

        panel = make_grid(torch.cat(rows, dim=0), nrow=n, padding=2)
    except ImportError:
        panel = torch.cat(
            [torch.cat([t[i] for i in range(n)], dim=2) for t in rows], dim=1
        )
    experiment.add_image(
        "val/coarse_to_fine_3guidedecoder_input_gt_s16_s8_s4_final",
        panel,
        global_step=int(module.current_epoch),
    )
