"""Load offline CXAS lung/zone caches produced by ``scripts/export_cxas_qata.py``.

Laterality: CXAS = anatomical patient L/R; this repo / QaTa GT = **image-half**
L/R (caption ``left lung`` ↔ left half of PNG). Prefer ``image_*`` keys for
LanGuide / zone prompts; ``*_anat`` keeps true anatomy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np

# Default cache roots (split inferred by caller)
DEFAULT_ANATOMY_ROOT = Path("outputs/anatomy")
PathLike = Union[Path, str]


def anatomy_dir(split: str, root: PathLike = DEFAULT_ANATOMY_ROOT) -> Path:
    return Path(root) / f"qata_{split}"


def stem_from_image_name(name: str) -> str:
    n = Path(str(name)).name
    if n.startswith("mask_"):
        n = n[len("mask_") :]
    return Path(n).stem


def load_cxas_lung(
    stem: str,
    *,
    split: str = "test",
    root: PathLike = DEFAULT_ANATOMY_ROOT,
    prefer: str = "image",
) -> Optional[Dict[str, np.ndarray]]:
    """Return lung masks or None if cache missing.

    ``prefer='image'`` → keys ``image_left_lung`` / ``image_right_lung`` (QaTa).
    ``prefer='anat'`` → anatomical left/right.
    Always includes ``lung``.
    """
    path = anatomy_dir(split, root) / f"{stem}_lung.npz"
    if not path.is_file():
        return None
    data = np.load(path)
    out = {k: data[k].astype(np.float32) for k in data.files}
    return out


def load_cxas_zones(
    stem: str,
    *,
    split: str = "test",
    root: PathLike = DEFAULT_ANATOMY_ROOT,
) -> Optional[Dict[str, np.ndarray]]:
    path = anatomy_dir(split, root) / f"{stem}_zones.npz"
    if not path.is_file():
        return None
    data = np.load(path)
    return {k: data[k].astype(np.float32) for k in data.files}


def lung_field_mask_for_bands(
    lung_cache: Dict[str, np.ndarray],
    *,
    prefer: str = "image",
) -> np.ndarray:
    """Combined lung silhouette for 内中外 geometry."""
    if prefer == "image":
        left = lung_cache.get("image_left_lung")
        right = lung_cache.get("image_right_lung")
        if left is not None and right is not None:
            return np.clip(left + right, 0, 1).astype(np.float32)
    return lung_cache.get("lung", np.zeros((1, 1), dtype=np.float32))


def side_lung_mask(
    lung_cache: Dict[str, np.ndarray],
    side: str,
    *,
    prefer: str = "image",
) -> np.ndarray:
    """``side`` in QaTa sense: ``left`` / ``right`` = image half."""
    if prefer == "image":
        key = f"image_{side}_lung"
        if key in lung_cache:
            return lung_cache[key]
    # anatomical: QaTa left (image) ≈ anat right
    anat = "right" if side == "left" else "left"
    key = f"{anat}_lung_anat"
    if key in lung_cache:
        return lung_cache[key]
    return lung_cache.get("lung", np.zeros((1, 1), dtype=np.float32))
