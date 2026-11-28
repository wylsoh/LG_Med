"""Lightweight visual cues for the prompt agent (no torch required).

In the full pipeline these cues would come from ConvNeXt / a lung detector.
Here we use a cheap intensity-based proxy so the agent loop can run offline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


ZONES = (
    "upper left lung",
    "middle left lung",
    "lower left lung",
    "upper right lung",
    "middle right lung",
    "lower right lung",
)


@dataclass
class VisualCues:
    """Compact, agent-readable summary of the image."""

    active_zones: List[str]
    zone_scores: Dict[str, float]
    n_hotspots: int
    laterality: str  # bilateral | unilateral | uncertain
    intensity_mean: float
    notes: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def as_agent_context(self) -> str:
        zones = ", ".join(self.active_zones) if self.active_zones else "none"
        top = sorted(self.zone_scores.items(), key=lambda x: -x[1])[:3]
        top_s = "; ".join(f"{k}={v:.3f}" for k, v in top)
        return (
            f"laterality_hint={self.laterality}; "
            f"hotspots≈{self.n_hotspots}; "
            f"active_zones=[{zones}]; "
            f"top_scores=[{top_s}]; "
            f"mean_intensity={self.intensity_mean:.3f}; "
            f"notes={self.notes}"
        )


def _to_gray(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        # CHW or HWC
        if arr.shape[0] in (1, 3) and arr.shape[0] < arr.shape[-1]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=-1)
    if arr.max() > 1.5:
        arr = arr / 255.0
    return arr


def extract_visual_cues(
    image: Optional[np.ndarray] = None,
    *,
    threshold: float = 0.55,
    mock_profile: Optional[str] = None,
) -> VisualCues:
    """Extract coarse lung-zone cues.

    Args:
        image: gray/RGB array. If None, use ``mock_profile``.
        threshold: relative score to keep a zone.
        mock_profile: ``bilateral`` | ``left`` | ``right`` | ``sparse``.
    """
    if image is None:
        return _mock_cues(mock_profile or "bilateral")

    gray = _to_gray(image)
    h, w = gray.shape
    # 2 rows (upper/lower-ish with mid) x 2 cols → 6 zones via 3x2 grid
    rows = np.array_split(np.arange(h), 3)
    cols = np.array_split(np.arange(w), 2)
    # left column first to match clinical phrasing in QaTa-style prompts
    order = [
        (0, 0, "upper left lung"),
        (1, 0, "middle left lung"),
        (2, 0, "lower left lung"),
        (0, 1, "upper right lung"),
        (1, 1, "middle right lung"),
        (2, 1, "lower right lung"),
    ]

    scores: Dict[str, float] = {}
    for ri, ci, name in order:
        patch = gray[np.ix_(rows[ri], cols[ci])]
        # Infection on CXR often appears as brighter opacities after normalize;
        # use high-intensity fraction as a crude proxy.
        scores[name] = float((patch > 0.65).mean() + 0.35 * patch.mean())

    # normalize scores to [0,1]
    mx = max(scores.values()) + 1e-6
    scores = {k: v / mx for k, v in scores.items()}
    active = [z for z in ZONES if scores[z] >= threshold]
    if not active:
        # keep top-1 so agent always has something
        active = [max(scores.items(), key=lambda x: x[1])[0]]

    left = sum(scores[z] for z in ZONES if "left" in z)
    right = sum(scores[z] for z in ZONES if "right" in z)
    if left > 0.15 and right > 0.15 and abs(left - right) < 0.35 * max(left, right):
        laterality = "bilateral"
    elif left >= right:
        laterality = "unilateral"
        active = [z for z in active if "left" in z] or active
    else:
        laterality = "unilateral"
        active = [z for z in active if "right" in z] or active

    # hotspot count ≈ number of strong zones (proxy for infected areas)
    n_hotspots = max(1, sum(1 for z in active if scores[z] >= threshold))

    notes = []
    if max(scores.values()) < 0.4:
        notes.append("weak_signal")
    if len(active) >= 4:
        notes.append("diffuse_pattern")

    return VisualCues(
        active_zones=active,
        zone_scores=scores,
        n_hotspots=n_hotspots,
        laterality=laterality,
        intensity_mean=float(gray.mean()),
        notes=notes,
    )


def _mock_cues(profile: str) -> VisualCues:
    scores = {z: 0.1 for z in ZONES}
    if profile == "left":
        scores["upper left lung"] = 0.9
        scores["middle left lung"] = 0.7
        active = ["upper left lung", "middle left lung"]
        lat, n = "unilateral", 2
    elif profile == "right":
        scores["lower right lung"] = 0.85
        active = ["lower right lung"]
        lat, n = "unilateral", 1
    elif profile == "sparse":
        scores["middle left lung"] = 0.6
        active = ["middle left lung"]
        lat, n = "unilateral", 1
    else:  # bilateral
        scores["upper left lung"] = 0.8
        scores["lower left lung"] = 0.75
        scores["middle right lung"] = 0.7
        scores["lower right lung"] = 0.65
        active = [
            "upper left lung",
            "lower left lung",
            "middle right lung",
            "lower right lung",
        ]
        lat, n = "bilateral", 4

    return VisualCues(
        active_zones=active,
        zone_scores=scores,
        n_hotspots=n,
        laterality=lat,
        intensity_mean=0.42,
        notes=["mock_features", f"profile={profile}"],
    )


def mask_zone_occupation(
    mask: np.ndarray,
    *,
    thresh: float = 0.5,
) -> Tuple[List[str], int, str]:
    """Measure which lung zones a predicted mask occupies (for feedback)."""
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 3:
        m = m.squeeze()
    bin_m = (m > thresh).astype(np.float32)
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
    occupied = []
    for ri, ci, name in order:
        patch = bin_m[np.ix_(rows[ri], cols[ci])]
        if patch.mean() > 0.02:
            occupied.append(name)

    # connected components as count proxy
    n = _count_components(bin_m > 0)
    left = any("left" in z for z in occupied)
    right = any("right" in z for z in occupied)
    if left and right:
        lat = "bilateral"
    elif left or right:
        lat = "unilateral"
    else:
        lat = "uncertain"
    return occupied, max(n, 1 if occupied else 0), lat


def _count_components(binary: np.ndarray) -> int:
    """4-connected component count without scipy."""
    vis = np.zeros_like(binary, dtype=bool)
    h, w = binary.shape
    count = 0
    for i in range(h):
        for j in range(w):
            if not binary[i, j] or vis[i, j]:
                continue
            count += 1
            stack = [(i, j)]
            vis[i, j] = True
            while stack:
                y, x = stack.pop()
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and binary[ny, nx] and not vis[ny, nx]:
                        vis[ny, nx] = True
                        stack.append((ny, nx))
    return count
