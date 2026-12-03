"""Mask-grounded lesion size phrases for QaTa-style English prompts.

Clinical reference (Chinese CXR reports → English intent only):
  - Normal: no lesion size ("未见实质性病变" / no parenchymal lesion).
  - Abnormal nodule example: location + morphology + size
    ("左下肺野…直径约6mm" → about 0.6 cm in lower left lung).

We do **not** copy Chinese report prose. Output stays in QaTa English
three-slot style, optionally injecting a short size/extent clause into the
quantity slot, e.g.::

  Unilateral pulmonary infection, one infected area about 0.6 cm, lower left lung.
  Bilateral pulmonary infection, two infected areas with extensive involvement, all left lung and all right lung.

Accuracy controls (important — CXR here usually lacks DICOM spacing):
  1. Measure bbox / area from the **mask** (GT or predicted), not free text.
  2. Convert px→cm with an explicit assumed FOV (default chest width 35 cm).
  3. Emit **numeric cm** only when the lesion looks **compact** (QC gates).
  4. Diffuse / irregular / multi-dominant masks get an **extent phrase**
     (focal / moderate / extensive involvement) instead of inventing cm.
  5. Round to clinical granularity; near-square → diameter; else H x W cm.
  6. Respect CXR-BERT ``max_length=24`` by falling back when the sentence
     would overflow.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class LesionMeasure:
    """One connected component in mask space."""

    area_px: int
    bbox_w_px: int
    bbox_h_px: int
    cy: float
    cx: float
    solidity: float  # area / bbox_area
    width_cm: float
    height_cm: float
    diameter_cm: float  # geometric mean of sides (≈ diameter for round)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SizeEstimate:
    """Sized phrase + QC metadata for one mask."""

    phrase: Optional[str]  # e.g. "about 0.6 cm" or "about 2.5 x 1.8 cm"
    ok: bool
    confidence: float  # 0..1
    reason: str
    measures: List[LesionMeasure] = field(default_factory=list)
    primary: Optional[LesionMeasure] = None
    cm_per_px: float = 0.0
    assumed_fov_width_cm: float = 35.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


def _binarize(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 3:
        m = m.squeeze()
    if m.max() > 1.5:
        return m > 127
    return m > 0.5


def _components(binary: np.ndarray) -> List[np.ndarray]:
    """Return list of boolean masks, one per 4-connected component."""
    vis = np.zeros_like(binary, dtype=bool)
    h, w = binary.shape
    out: List[np.ndarray] = []
    for i in range(h):
        for j in range(w):
            if not binary[i, j] or vis[i, j]:
                continue
            stack = [(i, j)]
            vis[i, j] = True
            cells = [(i, j)]
            while stack:
                y, x = stack.pop()
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and binary[ny, nx] and not vis[ny, nx]:
                        vis[ny, nx] = True
                        stack.append((ny, nx))
                        cells.append((ny, nx))
            comp = np.zeros_like(binary, dtype=bool)
            for y, x in cells:
                comp[y, x] = True
            out.append(comp)
    return out


def _round_cm(v: float) -> float:
    """Clinical-ish rounding: mm-scale one decimal; larger → 0.5 cm steps."""
    v = max(0.1, float(v))
    if v < 1.0:
        return round(v, 1)
    if v < 5.0:
        return round(v * 2) / 2.0  # 0.5 cm
    return round(v)


def _fmt_num(v: float) -> str:
    v = _round_cm(v)
    if abs(v - int(v)) < 1e-6:
        return str(int(v))
    return f"{v:.1f}"


def format_size_phrase(meas: LesionMeasure) -> str:
    """English size clause matching report intent (约 D mm / 约 a×b cm)."""
    w = _round_cm(meas.width_cm)
    h = _round_cm(meas.height_cm)
    # near-circular → diameter phrasing (cf. 直径约6mm)
    aspect = max(w, h) / max(min(w, h), 1e-6)
    if aspect <= 1.25:
        d = _round_cm(meas.diameter_cm)
        return f"about {_fmt_num(d)} cm"
    # taller x wider order like clinical "约 a×b cm" (use H x W)
    return f"about {_fmt_num(h)} x {_fmt_num(w)} cm"


def format_extent_phrase(area_ratio: float) -> str:
    """Non-numeric involvement phrase (aligned with rich Focal/Moderate/Extensive).

    Used when cm would be misleading (diffuse / irregular / multi-dominant).
    """
    level = extent_level_from_ratio(area_ratio)
    return f"with {level} involvement"


def extent_level_from_ratio(area_ratio: float) -> str:
    """Return focal | moderate | extensive from mask area fraction."""
    if area_ratio < 0.03:
        return "focal"
    if area_ratio < 0.08:
        return "moderate"
    return "extensive"


def estimate_lesion_size(
    mask: np.ndarray,
    *,
    assumed_fov_width_cm: float = 35.0,
    min_area_px: int = 8,  # allow ~6mm-scale nodules under 35cm FOV
    min_solidity: float = 0.20,
    max_area_ratio_for_size: float = 0.10,
    min_dominance: float = 0.55,
) -> SizeEstimate:
    """Estimate a size/extent phrase from a binary mask.

    - Compact dominant lesion → numeric ``about D cm`` / ``about H x W cm``.
    - Diffuse / low-solidity / no-dominant → ``with {focal|moderate|extensive} involvement``.
    - Empty / tiny components → ``ok=False`` (caller keeps classic).
    """
    binary = _binarize(mask)
    h, w = binary.shape
    cm_per_px = float(assumed_fov_width_cm) / float(max(w, 1))
    area_ratio = float(binary.mean())

    if not binary.any() or area_ratio < 1e-6:
        return SizeEstimate(
            phrase=None,
            ok=False,
            confidence=1.0,
            reason="no_lesion",
            cm_per_px=cm_per_px,
            assumed_fov_width_cm=assumed_fov_width_cm,
        )

    comps = _components(binary)
    measures: List[LesionMeasure] = []
    for comp in comps:
        area = int(comp.sum())
        if area < min_area_px:
            continue
        ys, xs = np.where(comp)
        bw = int(xs.max() - xs.min() + 1)
        bh = int(ys.max() - ys.min() + 1)
        bbox_area = max(bw * bh, 1)
        solidity = float(area) / float(bbox_area)
        width_cm = bw * cm_per_px
        height_cm = bh * cm_per_px
        diameter_cm = float(np.sqrt(width_cm * height_cm))
        measures.append(
            LesionMeasure(
                area_px=area,
                bbox_w_px=bw,
                bbox_h_px=bh,
                cy=float(ys.mean()),
                cx=float(xs.mean()),
                solidity=solidity,
                width_cm=width_cm,
                height_cm=height_cm,
                diameter_cm=diameter_cm,
            )
        )

    if not measures:
        # Still give extent from overall area if any pixels survived binarize
        phrase = format_extent_phrase(area_ratio)
        return SizeEstimate(
            phrase=phrase,
            ok=True,
            confidence=0.45,
            reason="extent_components_too_small",
            cm_per_px=cm_per_px,
            assumed_fov_width_cm=assumed_fov_width_cm,
        )

    measures.sort(key=lambda m: m.area_px, reverse=True)
    primary = measures[0]
    total_area = sum(m.area_px for m in measures)
    dominance = primary.area_px / max(total_area, 1)

    def _extent_result(reason: str, confidence: float) -> SizeEstimate:
        return SizeEstimate(
            phrase=format_extent_phrase(area_ratio),
            ok=True,
            confidence=confidence,
            reason=reason,
            measures=measures,
            primary=primary,
            cm_per_px=cm_per_px,
            assumed_fov_width_cm=assumed_fov_width_cm,
        )

    # Diffuse / large infection → extent phrase, not fake cm
    if area_ratio > max_area_ratio_for_size:
        return _extent_result("diffuse_extent", 0.7)

    if primary.solidity < min_solidity:
        return _extent_result("extent_low_solidity", 0.55)

    if dominance < min_dominance and len(measures) > 1:
        return _extent_result("extent_no_dominant", 0.55)

    phrase = format_size_phrase(primary)
    # confidence: compact, dominant, modest size
    conf = 0.55
    conf += 0.2 * min(1.0, primary.solidity)
    conf += 0.15 * min(1.0, dominance)
    if len(measures) == 1:
        conf += 0.1
    conf = float(min(0.98, conf))

    return SizeEstimate(
        phrase=phrase,
        ok=True,
        confidence=conf,
        reason="ok_cm",
        measures=measures,
        primary=primary,
        cm_per_px=cm_per_px,
        assumed_fov_width_cm=assumed_fov_width_cm,
    )


def inject_size_into_quantity(quantity: str, size_phrase: str) -> str:
    """Attach size clause to the quantity slot without breaking QaTa grammar."""
    q = quantity.strip().rstrip(".")
    sp = size_phrase.strip()
    if not sp:
        return q
    if sp in q:
        return q
    return f"{q} {sp}"


def estimate_token_len(text: str) -> int:
    """Whitespace/punctuation heuristic ≈ WordPiece count for gating."""
    # CXR-BERT WP ≈ 1.1–1.3 × whitespace tokens for this domain; pad a little.
    parts = [p for p in text.replace(",", " ").replace(".", " ").split() if p]
    return int(round(len(parts) * 1.25))


def fit_sized_prompt(
    nature: str,
    quantity: str,
    location: str,
    size_phrase: Optional[str],
    *,
    max_tokens: int = 24,
    compose_fn=None,
) -> Tuple[str, bool]:
    """Compose prompt with size if it fits ``max_tokens``; else classic slots."""
    from .prompt_agent import compose_prompt as _compose

    compose = compose_fn or _compose
    base = compose(nature, quantity, location)
    if not size_phrase:
        return base, False
    q2 = inject_size_into_quantity(quantity, size_phrase)
    sized = compose(nature, q2, location)
    if estimate_token_len(sized) <= max_tokens:
        return sized, True
    # try diameter-only shortening already in phrase; if still long, drop size
    return base, False


def size_feedback_notes(estimate: SizeEstimate) -> List[str]:
    """Notes the prompt agent can use when refining."""
    notes = [f"size_qc={estimate.reason}", f"size_conf={estimate.confidence:.2f}"]
    if estimate.ok and estimate.phrase:
        notes.append(f"size_phrase={estimate.phrase}")
    elif estimate.primary is not None:
        notes.append(
            f"primary_bbox_cm≈{estimate.primary.height_cm:.1f}x{estimate.primary.width_cm:.1f}"
        )
    return notes
