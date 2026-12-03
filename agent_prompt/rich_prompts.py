"""Generate more accurate / richer training prompts from GT masks.

The original QaTa text is almost only:
  Bilateral|Unilateral pulmonary infection, N infected area(s), <zones>.

This module builds prompts grounded on the segmentation mask so that
location / laterality match geometry, and optionally adds:
  - a short extent word (Focal / Moderate / Extensive)
  - a compact lesion-size clause (about D cm / about H x W cm)
both constrained to CXR-BERT max_length=24.

Size phrasing follows clinical report *intent* (cf. 直径约6mm) but stays in
QaTa English; see ``lesion_size.py`` — compact→cm, diffuse/irregular→extent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .features import mask_zone_occupation
from .lesion_size import estimate_lesion_size, fit_sized_prompt
from .prompt_agent import NUM_WORDS, compose_prompt


@dataclass
class PromptBundle:
    """Several prompt variants for one sample."""

    classic: str  # geometry-accurate QaTa 3-slot (no extent adjective)
    rich: str  # + Focal/Moderate/Extensive (still short)
    sized: str  # classic + cm or extent phrase when available / else classic
    zones: List[str]
    laterality: str
    n_areas: int
    extent: str  # focal | moderate | extensive
    area_ratio: float
    size_phrase: Optional[str] = None
    size_ok: bool = False
    size_confidence: float = 0.0
    size_reason: str = ""
    size_meta: Dict[str, Any] = field(default_factory=dict)

def _format_side(levels: Sequence[str], side: str) -> Optional[str]:
    """Compress upper/middle/lower on one side into QaTa-style phrasing."""
    order = ["upper", "middle", "lower"]
    lev = [x for x in order if x in levels]
    if not lev:
        return None
    if lev == order:
        return f"all {side} lung"
    return f"{' '.join(lev)} {side} lung"


def format_location(zones: Sequence[str]) -> str:
    """Match dataset style: 'all left lung and middle lower right lung'."""
    left, right = [], []
    for z in zones:
        if "left" in z:
            left.append(z.split()[0])  # upper|middle|lower
        elif "right" in z:
            right.append(z.split()[0])
    parts = []
    for side, levels in (("left", left), ("right", right)):
        phrase = _format_side(levels, side)
        if phrase:
            parts.append(phrase)
    return " and ".join(parts) if parts else "unspecified lung"


def _extent_from_ratio(area_ratio: float) -> str:
    if area_ratio < 0.03:
        return "focal"
    if area_ratio < 0.08:
        return "moderate"
    return "extensive"


def _quantity_phrase(n: int) -> str:
    n = int(max(1, min(10, n)))
    w = NUM_WORDS.get(n, str(n))
    return f"{w} infected area" if n == 1 else f"{w} infected areas"


def _choose_area_count(zones: Sequence[str], n_components: int, laterality: str) -> int:
    """Heuristic aligned with QaTa idioms (whole-lung → coarse area count)."""
    loc = format_location(zones)
    # "all left" + "all right" → typically "two infected areas" in the dataset
    if "all left lung" in loc and "all right lung" in loc:
        return 2
    if loc.startswith("all ") and " and " not in loc:
        return 1
    # otherwise prefer connected components, fall back to #zones
    n = n_components if n_components > 0 else len(zones)
    return int(max(1, min(6, n)))


def _zones_from_mask(bin_m: np.ndarray, *, min_frac: float = 0.04, min_mean: float = 0.008):
    """Occupy a zone if it holds enough of the mask mass or local density."""
    h, w = bin_m.shape
    rows = np.array_split(np.arange(h), 3)
    cols = np.array_split(np.arange(w), 2)
    order = [
        (0, 0, "upper left lung"),
        (1, 0, "middle left lung"),
        (2, 0, "lower left lung"),
        (0, 1, "upper right lung"),
        (1, 1, "middle right lung"),
        (2, 1, "lower right lung"),
    ]
    total = float(bin_m.sum()) + 1e-6
    occupied = []
    for ri, ci, name in order:
        patch = bin_m[np.ix_(rows[ri], cols[ci])]
        if patch.sum() / total >= min_frac or float(patch.mean()) >= min_mean:
            occupied.append(name)
    return occupied


def prompts_from_mask(
    mask: np.ndarray,
    *,
    zone_thresh: float = 0.02,
) -> PromptBundle:
    """Build classic + rich prompts from a binary / soft GT mask."""
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 3:
        m = m.squeeze()
    if m.max() > 1.5:
        m = (m > 127).astype(np.float32)
    else:
        m = (m > 0.5).astype(np.float32)

    # components from shared helper; zones with mass-aware rule
    _zones_legacy, n_comp, _lat_legacy = mask_zone_occupation(m, thresh=0.5)
    zones = _zones_from_mask(m)
    if not zones:
        zones = _zones_legacy or ["unspecified lung"]
        n_comp = max(n_comp, 1)

    left = any("left" in z for z in zones)
    right = any("right" in z for z in zones)
    if left and right:
        lat = "bilateral"
    elif left or right:
        lat = "unilateral"
    else:
        lat = "uncertain"

    area_ratio = float(m.mean())
    extent = _extent_from_ratio(area_ratio)
    n_areas = _choose_area_count(zones, n_comp, lat)
    location = format_location(zones) if zones != ["unspecified lung"] else "unspecified lung"

    nature = (
        "Bilateral pulmonary infection"
        if lat == "bilateral"
        else "Unilateral pulmonary infection"
    )
    quantity = _quantity_phrase(n_areas)
    classic = compose_prompt(nature, quantity, location)

    # Rich but compact: prepend extent adjective; still ~CXR-BERT 24 tokens
    # "Bilateral pulmonary infection" → "Extensive bilateral pulmonary infection"
    extent_cap = extent.capitalize()
    rich_nature = f"{extent_cap} {nature[0].lower()}{nature[1:]}"
    rich = compose_prompt(rich_nature, quantity, location)

    # Sized: cm if compact; else focal/moderate/extensive involvement (plan A).
    # Do not stack rich "Extensive …" nature + quantity extent (token budget).
    size_est = estimate_lesion_size(m)
    sized, used_size = fit_sized_prompt(
        nature, quantity, location, size_est.phrase if size_est.ok else None
    )
    if not used_size:
        sized = classic

    return PromptBundle(
        classic=classic,
        rich=rich,
        sized=sized,
        zones=list(zones),
        laterality=lat,
        n_areas=n_areas,
        extent=extent,
        area_ratio=area_ratio,
        size_phrase=size_est.phrase if used_size else None,
        size_ok=bool(used_size),
        size_confidence=float(size_est.confidence),
        size_reason=size_est.reason if used_size else size_est.reason,
        size_meta={
            "assumed_fov_width_cm": size_est.assumed_fov_width_cm,
            "cm_per_px": round(size_est.cm_per_px, 5),
            "n_components_kept": len(size_est.measures),
        },
    )
