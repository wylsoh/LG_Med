"""Consistency feedback between a prompt and a (pseudo) segmentation mask."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .features import VisualCues, mask_zone_occupation
from .prompt_agent import PromptDraft


def _zones_from_location(location: str) -> List[str]:
    loc = location.lower()
    zones = []
    for side in ("left", "right"):
        for level in ("upper", "middle", "lower"):
            name = f"{level} {side} lung"
            if name in loc:
                zones.append(name)
        # "all left lung" style
        if f"all {side} lung" in loc:
            zones.extend([f"{lv} {side} lung" for lv in ("upper", "middle", "lower")])
    # de-dup preserve order
    seen = set()
    out = []
    for z in zones:
        if z not in seen:
            seen.add(z)
            out.append(z)
    return out


def _count_from_quantity(quantity: str) -> Optional[int]:
    q = quantity.lower()
    mapping = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }
    # prefer longer words first (e.g. thirteen not three) — N/A here, but keep order stable
    for w, n in mapping.items():
        if w in q:
            return n
    return None


def _laterality_from_nature(nature: str) -> str:
    n = nature.lower()
    if "bilateral" in n:
        return "bilateral"
    if "unilateral" in n:
        return "unilateral"
    return "uncertain"


def build_feedback(
    draft: PromptDraft,
    cues: VisualCues,
    mask: Optional[np.ndarray] = None,
    *,
    quantity_abs_tol: int = 2,
) -> Dict[str, Any]:
    """Compare prompt slots against cues and optional mask geometry.

    Laterality / location drive consistency. Quantity only flags a mismatch when
    |prompt_count - mask_count| >= ``quantity_abs_tol`` (default 2) so refine
    does not chase GT phrasing like "two areas" vs multi-zone occupancy.
    """
    prompt_lat = _laterality_from_nature(draft.nature)
    prompt_zones = _zones_from_location(draft.location)
    prompt_count = _count_from_quantity(draft.quantity)

    size_info: Dict[str, Any] = {
        "size_ok": False,
        "size_phrase": None,
        "size_confidence": 0.0,
        "size_reason": "no_mask",
    }
    if mask is not None:
        mask_zones, mask_count, mask_lat = mask_zone_occupation(mask)
        from .lesion_size import estimate_lesion_size

        size_est = estimate_lesion_size(mask)
        size_info = {
            "size_ok": bool(size_est.ok),
            "size_phrase": size_est.phrase,
            "size_confidence": float(size_est.confidence),
            "size_reason": size_est.reason,
        }
    else:
        # no real mask yet: treat cues as a noisy observation of the image
        mask_zones = list(cues.active_zones)
        mask_count = int(cues.n_hotspots)
        mask_lat = cues.laterality

    loc_mismatch = bool(prompt_zones) and set(prompt_zones) != set(mask_zones)
    # if prompt zones empty, force mismatch so refine fills them
    if not prompt_zones and mask_zones:
        loc_mismatch = True

    count_delta = (
        abs(prompt_count - mask_count) if prompt_count is not None else 0
    )
    count_mismatch = prompt_count is not None and count_delta >= max(1, int(quantity_abs_tol))
    lat_mismatch = prompt_lat != "uncertain" and mask_lat != "uncertain" and prompt_lat != mask_lat

    # Primary slots for "ok": laterality + location (quantity is soft)
    primary_ok = not (loc_mismatch or lat_mismatch)
    ok = primary_ok and not count_mismatch
    return {
        "ok": ok,
        "primary_ok": primary_ok,
        "location_mismatch": loc_mismatch,
        "count_mismatch": count_mismatch,
        "laterality_mismatch": lat_mismatch,
        "prompt_zones": prompt_zones,
        "mask_zones": mask_zones,
        "prompt_count": prompt_count,
        "mask_count": mask_count,
        "count_delta": count_delta,
        "quantity_abs_tol": int(quantity_abs_tol),
        "prompt_laterality": prompt_lat,
        "mask_laterality": mask_lat,
        "score": float(ok),
        **size_info,
    }


def synthesize_pseudo_mask_from_cues(
    cues: VisualCues,
    size: int = 224,
) -> np.ndarray:
    """Paint active zones into a pseudo-mask for offline demos / unit tests."""
    mask = np.zeros((size, size), dtype=np.float32)
    rows = np.array_split(np.arange(size), 3)
    cols = np.array_split(np.arange(size), 2)
    mapping = {
        "upper left lung": (0, 0),
        "middle left lung": (1, 0),
        "lower left lung": (2, 0),
        "upper right lung": (0, 1),
        "middle right lung": (1, 1),
        "lower right lung": (2, 1),
    }
    for z in cues.active_zones:
        if z not in mapping:
            continue
        ri, ci = mapping[z]
        rr, cc = rows[ri], cols[ci]
        # blob in zone center
        cy, cx = (rr[0] + rr[-1]) // 2, (cc[0] + cc[-1]) // 2
        yy, xx = np.ogrid[:size, :size]
        blob = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (size * 0.08) ** 2
        mask[blob] = 1.0
    return mask
