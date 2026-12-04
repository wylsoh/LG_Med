"""Radiograph lung-field / lung-zone partitioning for prompt grounding.

Mirrors SGSeg / QaTa location style (upper|middle|lower × left|right) and
extends it with the textbook 内带/中带/外带 (inner / central / outer) belts
from standard CXR lung-field charts:

* **Fields (上中下野)** — split each lung *height* into thirds
  (proxy for 2nd / 4th anterior-rib lines when ribs are unavailable).
* **Bands (内中外带)** — split each lung *width* into thirds relative to the
  mediastinum: inner = medial, outer = lateral chest wall.

Image convention matches this repo / SGSeg: left half → ``left lung``,
right half → ``right lung`` (same as existing ``rich_prompts`` / QaTa English).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .lesion_size import estimate_token_len
from .prompt_agent import compose_prompt

# Vertical fields (上 / 中 / 下 肺野)
FIELDS = ("upper", "middle", "lower")
# Horizontal belts (内 / 中 / 外 带). "central" avoids clashing with field "middle".
BANDS = ("inner", "central", "outer")

FIELD_ZONES = tuple(f"{lv} {side} lung" for side in ("left", "right") for lv in FIELDS)
BAND_ZONES = tuple(f"{bd} {side} lung" for side in ("left", "right") for bd in BANDS)
GRID_ZONES = tuple(
    f"{lv} {bd} {side} lung"
    for side in ("left", "right")
    for lv in FIELDS
    for bd in BANDS
)


def _binarize(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 3:
        m = m.squeeze()
    if m.max() > 1.5:
        return (m > 127).astype(np.float32)
    return (m > 0.5).astype(np.float32)


def _to_gray_u8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[0] in (1, 3) and arr.shape[0] < arr.shape[-1]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=-1)
    if arr.dtype != np.uint8:
        a = arr.astype(np.float32)
        if a.max() <= 1.5:
            a = a * 255.0
        arr = np.clip(a, 0, 255).astype(np.uint8)
    return arr


def _side_largest_cc_info(
    side_bin: np.ndarray,
) -> Optional[Dict[str, object]]:
    """Largest CC on one hemithorax: area, local col span, row span."""
    import cv2

    b = (side_bin > 0).astype(np.uint8)
    if int(b.sum()) == 0:
        return None
    n, labels, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n <= 1:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    blob = labels == best
    cols = np.where(blob.any(axis=0))[0]
    rows = np.where(blob.any(axis=1))[0]
    if cols.size == 0 or rows.size == 0:
        return None
    return {
        "area": float(stats[best, cv2.CC_STAT_AREA]),
        "c0": int(cols[0]),
        "c1": int(cols[-1]) + 1,
        "r0": int(rows[0]),
        "r1": int(rows[-1]) + 1,
        "blob": blob.astype(np.float32),
    }


def estimate_lung_mask(
    image: np.ndarray,
    *,
    infection: Optional[np.ndarray] = None,
    cxas_lung: Optional[np.ndarray] = None,
    image_name: Optional[str] = None,
    split: str = "test",
) -> np.ndarray:
    """Lung-field mask for 内中外 geometry.

    Priority:
      1. ``cxas_lung`` array if given
      2. offline CXAS cache via ``image_name`` + ``split``
      3. simple hemithorax prior (inset half) — same spirit as fields

    Returns float32 {0,1}, same HxW as ``image``.
    """
    import cv2

    gray = _to_gray_u8(image)
    h, w = gray.shape

    if cxas_lung is not None:
        m = _binarize(cxas_lung)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        return m.astype(np.float32)

    if image_name:
        try:
            from .cxas_io import (
                lung_field_mask_for_bands,
                load_cxas_lung,
                stem_from_image_name,
            )

            cache = load_cxas_lung(stem_from_image_name(image_name), split=split)
            if cache is not None:
                m = lung_field_mask_for_bands(cache, prefer="image")
                if m.shape != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                return m.astype(np.float32)
        except Exception:
            pass

    # Fallback: inset hemithorax (simple bands prior; no noisy intensity CC)
    out = np.zeros((h, w), dtype=np.float32)
    mid = w // 2
    y0, y1 = int(round(h * 0.05)), int(round(h * 0.92))
    left_cols = _side_band_cols(w, "left")
    right_cols = _side_band_cols(w, "right")
    if infection is not None:
        inf = _binarize(infection)
        if inf.shape != (h, w):
            inf = cv2.resize(inf, (w, h), interpolation=cv2.INTER_NEAREST)
        for cols, x0, x1 in (
            (left_cols, 0, mid),
            (right_cols, mid, w),
        ):
            if float(inf[:, x0:x1].sum()) == 0:
                continue
            rows = np.where(inf[:, x0:x1].sum(axis=1) > 0)[0]
            if rows.size == 0:
                continue
            pad = max(4, int(round(0.1 * (int(rows[-1]) - int(rows[0]) + 1))))
            ys = max(y0, int(rows[0]) - pad)
            ye = min(y1, int(rows[-1]) + 1 + pad)
            out[ys:ye, int(cols[0]) : int(cols[-1]) + 1] = 1.0
    if float(out.sum()) == 0:
        out[y0:y1, int(left_cols[0]) : int(left_cols[-1]) + 1] = 1.0
        out[y0:y1, int(right_cols[0]) : int(right_cols[-1]) + 1] = 1.0
    return out


def _lung_from_largest_infection_cc(inf: np.ndarray) -> np.ndarray:
    """Same geometry as :func:`estimate_lung_mask` without needing the CXR."""
    # reuse via a dummy gray image
    h, w = inf.shape
    dummy = np.full((h, w), 128, dtype=np.uint8)
    return estimate_lung_mask(dummy, infection=inf)


def _largest_cc_binary(binary: np.ndarray) -> np.ndarray:
    """Keep the single largest 8-connected component."""
    import cv2

    b = (binary > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n <= 1:
        return b.astype(np.float32)
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    return (labels == best).astype(np.float32)


def _lung_halves(w: int) -> Tuple[np.ndarray, np.ndarray]:
    """Pixel columns for left / right image halves (QaTa/SGSeg laterality)."""
    mid = w // 2
    return np.arange(0, mid), np.arange(mid, w)


def _side_band_cols(
    w: int,
    side: str,
    *,
    outer_inset_frac: float = 0.28,
) -> np.ndarray:
    """Simple band column span — like fields' half, but clearly narrower.

    Fields use the full image half. Bands drop ~28% from the lateral edge
    (and a small medial gap) so I/C/O boxes stay tighter than U/M/L.
    """
    left, right = _lung_halves(w)
    half = left if side == "left" else right
    n = int(half.size)
    lat = int(round(n * outer_inset_frac))
    med = int(round(n * 0.06))  # tiny gap off the midline
    lat = max(0, min(lat, n // 3))
    med = max(0, min(med, n // 8))
    if side == "left":
        # half[0]=outer edge … half[-1]=midline → keep mid-ward slice
        return half[lat : n - med] if n - med > lat else half[lat:]
    return half[med : n - lat] if n - lat > med else half[med:]


def _side_lung_cols(
    lung_m: np.ndarray,
    side: str,
    row_idx: Optional[np.ndarray] = None,
    *,
    pad_frac: float = 0.03,
    min_width_frac: float = 0.25,
    use_largest_cc: bool = True,
) -> np.ndarray:
    """Columns for 内中外.

    If ``lung_m`` looks like a real silhouette (CXAS / sparse mask), use its
    column support on this side. Otherwise fall back to inset image half.
    """
    h, w = lung_m.shape
    half_fallback = _side_band_cols(w, side)
    left, right = _lung_halves(w)
    half = left if side == "left" else right
    rows = np.arange(h) if row_idx is None else np.asarray(row_idx)
    side_mask = np.zeros_like(lung_m, dtype=np.float32)
    side_mask[:, half] = lung_m[:, half]
    dens = float(side_mask.mean())
    # full half rectangles dens≈0.3–0.5; CXAS lung dens typically << 0.25 on half
    if dens < 1e-6 or dens > 0.42:
        return half_fallback
    if use_largest_cc:
        side_mask = _largest_cc_binary(side_mask)
    region = side_mask[np.ix_(rows, half)]
    col_mass = region.sum(axis=0)
    nz = np.where(col_mass > 0)[0]
    if nz.size == 0:
        col_mass = side_mask[:, half].sum(axis=0)
        nz = np.where(col_mass > 0)[0]
        if nz.size == 0:
            return half_fallback
    i0, i1 = int(nz[0]), int(nz[-1]) + 1
    min_w = max(3, int(round(half.size * min_width_frac)))
    if (i1 - i0) < min_w:
        if side == "left":
            i1 = half.size
            i0 = max(0, i1 - min_w)
        else:
            i0 = 0
            i1 = min(half.size, min_w)
    pad = max(1, int(round((i1 - i0) * pad_frac)))
    i0 = max(0, i0 - pad)
    i1 = min(half.size, i1 + pad)
    return half[i0:i1]


def _side_lung_rows(
    bin_m: np.ndarray,
    side: str,
    col_idx: Optional[np.ndarray] = None,
    *,
    pad_frac: float = 0.05,
) -> np.ndarray:
    """Row span of mask on one side (for drawing belts only over the lung height)."""
    h, w = bin_m.shape
    left, right = _lung_halves(w)
    cols = left if side == "left" else right
    if col_idx is not None:
        cols = np.asarray(col_idx)
    region = bin_m[:, cols] if cols.size else bin_m
    row_mass = region.sum(axis=1)
    nz = np.where(row_mass > 0)[0]
    if nz.size == 0:
        return np.arange(h)
    y0, y1 = int(nz[0]), int(nz[-1]) + 1
    pad = max(1, int(round((y1 - y0) * pad_frac)))
    y0 = max(0, y0 - pad)
    y1 = min(h, y1 + pad)
    return np.arange(y0, y1)


def _band_slices_for_side(cols: np.ndarray, side: str) -> Dict[str, np.ndarray]:
    """Map inner/central/outer → equal-width thirds of ``cols`` (lung span).

    Left lung: lateral wall is the *left* edge → outer, central, inner toward mediastinum.
    Right lung: mediastinum is the *left* edge of the span → inner, central, outer.
    """
    if cols.size < 3:
        # degenerate — assign all cols to central
        return {"inner": cols, "central": cols, "outer": cols}
    parts = np.array_split(cols, 3)
    if side == "left":
        return {"outer": parts[0], "central": parts[1], "inner": parts[2]}
    return {"inner": parts[0], "central": parts[1], "outer": parts[2]}


def _occupy(
    patch: np.ndarray,
    total: float,
    *,
    min_frac: float,
    min_mean: float,
) -> bool:
    if patch.size == 0:
        return False
    return float(patch.sum()) / total >= min_frac or float(patch.mean()) >= min_mean


def field_zones_from_mask(
    mask: np.ndarray,
    *,
    min_frac: float = 0.04,
    min_mean: float = 0.008,
) -> List[str]:
    """Occupy upper/middle/lower × left/right (existing 3×2 grid)."""
    bin_m = _binarize(mask)
    h, w = bin_m.shape
    rows = np.array_split(np.arange(h), 3)
    left_cols, right_cols = _lung_halves(w)
    order = [
        (0, left_cols, "upper left lung"),
        (1, left_cols, "middle left lung"),
        (2, left_cols, "lower left lung"),
        (0, right_cols, "upper right lung"),
        (1, right_cols, "middle right lung"),
        (2, right_cols, "lower right lung"),
    ]
    total = float(bin_m.sum()) + 1e-6
    out: List[str] = []
    for ri, cols, name in order:
        patch = bin_m[np.ix_(rows[ri], cols)]
        if _occupy(patch, total, min_frac=min_frac, min_mean=min_mean):
            out.append(name)
    return out


def band_zones_from_mask(
    mask: np.ndarray,
    *,
    min_frac: float = 0.04,
    min_mean: float = 0.008,
) -> List[str]:
    """Occupy inner/central/outer × left/right (内中外带 only)."""
    bin_m = _binarize(mask)
    h, w = bin_m.shape
    rows = np.arange(h)
    total = float(bin_m.sum()) + 1e-6
    out: List[str] = []
    for side in ("left", "right"):
        cols = _side_band_cols(w, side)
        slices = _band_slices_for_side(cols, side)
        for bd in BANDS:
            patch = bin_m[np.ix_(rows, slices[bd])]
            if _occupy(patch, total, min_frac=min_frac, min_mean=min_mean):
                out.append(f"{bd} {side} lung")
    return out


def grid_zones_from_mask(
    mask: np.ndarray,
    *,
    min_frac: float = 0.03,
    min_mean: float = 0.006,
) -> List[Tuple[str, str, str, float]]:
    """Occupy field×band×side cells; returns (field, band, side, mass_frac)."""
    bin_m = _binarize(mask)
    h, w = bin_m.shape
    rows = np.array_split(np.arange(h), 3)
    total = float(bin_m.sum()) + 1e-6
    cells: List[Tuple[str, str, str, float]] = []
    for side in ("left", "right"):
        cols = _side_band_cols(w, side)
        slices = _band_slices_for_side(cols, side)
        for ri, lv in enumerate(FIELDS):
            for bd in BANDS:
                patch = bin_m[np.ix_(rows[ri], slices[bd])]
                mass = float(patch.sum()) / total
                if mass >= min_frac or float(patch.mean()) >= min_mean:
                    cells.append((lv, bd, side, mass))
    cells.sort(key=lambda t: -t[3])
    return cells


def _format_side_levels(levels: Sequence[str], side: str, order: Sequence[str]) -> Optional[str]:
    lev = [x for x in order if x in levels]
    if not lev:
        return None
    if list(lev) == list(order):
        return f"all {side} lung"
    return f"{' '.join(lev)} {side} lung"


def format_location_fields(
    zones: Sequence[str],
    *,
    compress_all: bool = True,
) -> str:
    """QaTa/SGSeg style: ``all left lung and middle lower right lung``.

    ``compress_all=False`` keeps ``upper middle lower {side} lung`` for Fig.4 tags.
    """
    left, right = [], []
    for z in zones:
        parts = z.split()
        if len(parts) < 2:
            continue
        lv = parts[0]
        if lv not in FIELDS:
            continue
        if "left" in z:
            left.append(lv)
        elif "right" in z:
            right.append(lv)
    parts = []
    for side, levels in (("left", left), ("right", right)):
        if not compress_all:
            lev = [x for x in FIELDS if x in levels]
            if lev:
                parts.append(f"{' '.join(lev)} {side} lung")
                continue
        phrase = _format_side_levels(levels, side, FIELDS)
        if phrase:
            parts.append(phrase)
    return " and ".join(parts) if parts else "unspecified lung"


def expand_all_location(location: str, *, mode: str = "fields") -> str:
    """Expand ``all {side} lung`` into explicit zone words for conceptual viz."""
    loc = str(location or "").strip().rstrip(".")
    if mode == "bands":
        repl = "inner central outer"
    else:
        repl = "upper middle lower"
    out = loc
    for side in ("left", "right"):
        out = out.replace(f"all {side} lung", f"{repl} {side} lung")
    return out



def format_location_bands(
    zones: Sequence[str],
    *,
    compress_all: bool = True,
) -> str:
    """Bands-only: ``inner outer left lung and central right lung``.

    If ``compress_all=False``, keep ``inner central outer {side} lung`` so Fig.4
    keyword tags can attach to each belt word (instead of collapsing to ``all``).
    """
    left, right = [], []
    for z in zones:
        parts = z.split()
        if len(parts) < 2:
            continue
        bd = parts[0]
        if bd not in BANDS:
            continue
        if "left" in z:
            left.append(bd)
        elif "right" in z:
            right.append(bd)
    parts = []
    for side, levels in (("left", left), ("right", right)):
        if not compress_all:
            lev = [x for x in BANDS if x in levels]
            if lev:
                parts.append(f"{' '.join(lev)} {side} lung")
                continue
        phrase = _format_side_levels(levels, side, BANDS)
        if phrase:
            parts.append(phrase)
    return " and ".join(parts) if parts else "unspecified lung"


def format_location_grid(
    cells: Sequence[Tuple[str, str, str, float]],
    *,
    max_cells: int = 4,
) -> str:
    """Field×band location with compression for CXR-BERT token budget.

    Examples:
      - all 9 cells on a side → ``all left lung``
      - one band, several fields → ``outer upper middle left lung``
      - one field, several bands → ``lower inner central right lung``
      - sparse → ``upper outer left lung and lower inner right lung``
    """
    if not cells:
        return "unspecified lung"

    by_side: Dict[str, List[Tuple[str, str, float]]] = {"left": [], "right": []}
    for lv, bd, side, mass in cells:
        by_side.setdefault(side, []).append((lv, bd, mass))

    parts: List[str] = []
    for side in ("left", "right"):
        items = by_side.get(side) or []
        if not items:
            continue
        fields = {lv for lv, _, _ in items}
        bands = {bd for _, bd, _ in items}
        if fields == set(FIELDS) and bands == set(BANDS):
            parts.append(f"all {side} lung")
            continue
        if len(bands) == 1 and len(fields) >= 1:
            bd = next(iter(bands))
            lev = [f for f in FIELDS if f in fields]
            if lev == list(FIELDS):
                # whole lung height, one belt → "outer left lung"
                parts.append(f"{bd} {side} lung")
            else:
                # field(s) then band: "upper middle outer left lung"
                parts.append(f"{' '.join(lev)} {bd} {side} lung")
            continue
        if len(fields) == 1 and len(bands) >= 1:
            lv = next(iter(fields))
            bds = [b for b in BANDS if b in bands]
            if bds == list(BANDS):
                parts.append(f"{lv} {side} lung")
            else:
                parts.append(f"{lv} {' '.join(bds)} {side} lung")
            continue
        # sparse / mixed: keep highest-mass cells, list in clinical order
        items_sorted = sorted(items, key=lambda t: -t[2])[:max_cells]
        ordered = sorted(
            items_sorted,
            key=lambda t: (FIELDS.index(t[0]), BANDS.index(t[1])),
        )
        bits = [f"{lv} {bd}" for lv, bd, _ in ordered]
        if len(bits) == 1:
            parts.append(f"{bits[0]} {side} lung")
        else:
            parts.append(f"{' and '.join(bits)} {side} lung")
    return " and ".join(parts) if parts else "unspecified lung"


def fit_location_prompt(
    nature: str,
    quantity: str,
    location: str,
    *,
    fallback_location: Optional[str] = None,
    max_tokens: int = 24,
) -> str:
    """Compose prompt; if over token budget, fall back to shorter location."""
    text = compose_prompt(nature, quantity, location)
    if estimate_token_len(text) <= max_tokens:
        return text
    if fallback_location and fallback_location != location:
        alt = compose_prompt(nature, quantity, fallback_location)
        if estimate_token_len(alt) <= max_tokens:
            return alt
    # last resort: truncate location words
    words = location.split()
    while len(words) > 3:
        words = words[:-1]
        alt = compose_prompt(nature, quantity, " ".join(words))
        if estimate_token_len(alt) <= max_tokens:
            return alt
    return compose_prompt(nature, quantity, fallback_location or "unspecified lung")


# ---------------------------------------------------------------------------
# Original QaTa fields → bands (Fig.4-style text↔region correspondence)
# ---------------------------------------------------------------------------

def parse_field_location(location: str) -> Dict[str, List[str]]:
    """Parse QaTa location into ``{side: [upper|middle|lower]|['all']}``.

    Handles ``all left lung``, ``middle lower right lung``, and bilateral
    phrases joined by ``and`` (same grammar as SGSeg / QaTa GT).
    """
    loc = str(location or "").strip().rstrip(".").lower()
    out: Dict[str, List[str]] = {"left": [], "right": []}
    if not loc or loc == "unspecified lung":
        return out

    # split bilateral: "... left lung and ... right lung"
    chunks: List[str] = []
    if " and " in loc:
        for chunk in loc.split(" and "):
            chunks.append(chunk.strip())
    else:
        chunks = [loc]

    for chunk in chunks:
        side = "left" if "left" in chunk else ("right" if "right" in chunk else None)
        if side is None:
            continue
        if chunk.startswith("all ") or " all " in f" {chunk} ":
            out[side] = ["all"]
            continue
        levels = [lv for lv in FIELDS if lv in chunk.split() or lv in chunk]
        # prefer token membership to avoid 'middle' false hits
        toks = chunk.replace(",", " ").split()
        levels = [lv for lv in FIELDS if lv in toks]
        if levels:
            out[side] = levels
        elif "lung" in chunk:
            out[side] = ["all"]
    return out


def _field_row_indices(h: int, fields: Sequence[str]) -> np.ndarray:
    rows = np.array_split(np.arange(h), 3)
    if not fields or fields == ["all"] or set(fields) >= set(FIELDS):
        return np.arange(h)
    idx = [FIELDS.index(f) for f in fields if f in FIELDS]
    if not idx:
        return np.arange(h)
    return np.concatenate([rows[i] for i in sorted(set(idx))])


def bands_in_side_region(
    infection: np.ndarray,
    side: str,
    fields: Sequence[str],
    *,
    lung: Optional[np.ndarray] = None,
    min_frac: float = 0.04,
    min_mean: float = 0.008,
) -> List[str]:
    """Which 内中外带 the infection occupies inside the original 上中下 rows.

    Geometry: CXAS / lung silhouette column span when available, else inset half.
    """
    inf = _binarize(infection)
    h, w = inf.shape
    lung_m = _binarize(lung) if lung is not None else inf
    if lung_m.shape != inf.shape:
        import cv2

        lung_m = cv2.resize(lung_m, (w, h), interpolation=cv2.INTER_NEAREST)
    row_idx = _field_row_indices(h, fields)
    cols = _side_lung_cols(lung_m, side, row_idx=None)
    if row_idx.size == 0 or cols.size == 0:
        return []
    region = inf[np.ix_(row_idx, cols)]
    total = float(region.sum()) + 1e-6
    if total <= 1e-5:
        return []
    slices = _band_slices_for_side(cols, side)
    col0 = int(cols[0])
    occupied: List[str] = []
    for bd in BANDS:
        abs_cols = slices[bd]
        local = abs_cols - col0
        local = local[(local >= 0) & (local < region.shape[1])]
        if local.size == 0:
            continue
        patch = region[:, local]
        if _occupy(patch, total, min_frac=min_frac, min_mean=min_mean):
            occupied.append(bd)
    return occupied


def convert_fields_prompt_to_bands(
    description: str,
    mask: np.ndarray,
    *,
    image: Optional[np.ndarray] = None,
    lung: Optional[np.ndarray] = None,
    image_name: Optional[str] = None,
    split: str = "test",
    max_tokens: int = 24,
) -> Dict[str, object]:
    """Keep original nature/quantity; replace location upper/middle/lower → bands.

    Belt geometry: CXAS lung cache if available, else simple inset half.
    Occupancy from infection ``mask``.
    """
    from utils.text_slots import split_description

    nature, quantity, location = split_description(description)
    parsed = parse_field_location(location)
    if lung is None and image is not None:
        lung = estimate_lung_mask(
            image, infection=mask, image_name=image_name, split=split
        )
    elif lung is None:
        lung = _binarize(mask)  # last resort

    band_zones: List[str] = []
    per_side: Dict[str, List[str]] = {}
    for side in ("left", "right"):
        fields = parsed.get(side) or []
        if not fields:
            continue
        bands = bands_in_side_region(mask, side, fields, lung=lung)
        if not bands:
            # fall back: whole-lung bands if field-restricted region is empty
            bands = bands_in_side_region(mask, side, ["all"], lung=lung)
        per_side[side] = bands
        for bd in bands:
            band_zones.append(f"{bd} {side} lung")

    loc_bands = format_location_bands(band_zones) if band_zones else location
    loc_bands_explicit = (
        format_location_bands(band_zones, compress_all=False) if band_zones else location
    )
    prompt = fit_location_prompt(
        nature, quantity, loc_bands, fallback_location=location, max_tokens=max_tokens
    )
    prompt_explicit = fit_location_prompt(
        nature,
        quantity,
        loc_bands_explicit,
        fallback_location=loc_bands,
        max_tokens=max_tokens,
    )
    return {
        "nature": nature,
        "quantity": quantity,
        "location_fields": location,
        "location_bands": loc_bands,
        "location_bands_explicit": loc_bands_explicit,
        "parsed_fields": parsed,
        "band_zones": band_zones,
        "bands_per_side": per_side,
        "prompt_fields": compose_prompt(nature, quantity, location),
        "prompt_bands": prompt,
        "prompt_bands_explicit": prompt_explicit,
        "lung": lung,
    }


def _bbox_from_mask(
    patch_mask: np.ndarray,
    row0: int,
    col0: int,
    *,
    pad: int = 2,
    full_h: Optional[int] = None,
    full_w: Optional[int] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Return tight (x0,y0,x1,y1) in full-image coords, or None if empty."""
    ys, xs = np.where(patch_mask > 0)
    if ys.size == 0:
        return None
    y0 = int(ys.min()) + row0 - pad
    y1 = int(ys.max()) + row0 + 1 + pad
    x0 = int(xs.min()) + col0 - pad
    x1 = int(xs.max()) + col0 + 1 + pad
    if full_h is not None:
        y0, y1 = max(0, y0), min(full_h, y1)
    if full_w is not None:
        x0, x1 = max(0, x0), min(full_w, x1)
    return x0, y0, x1, y1


def _largest_cc_mask(patch: np.ndarray, *, min_pixels: int = 8) -> np.ndarray:
    """Keep only the largest 4-connected component (Fig.4-style tight lesion box)."""
    binary = patch > 0
    if not binary.any():
        return np.zeros_like(patch, dtype=np.float32)
    h, w = binary.shape
    vis = np.zeros_like(binary, dtype=bool)
    best = None
    best_n = 0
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
            if len(cells) > best_n:
                best_n = len(cells)
                best = cells
    out = np.zeros_like(patch, dtype=np.float32)
    if best is None or best_n < min_pixels:
        return out
    for y, x in best:
        out[y, x] = 1.0
    return out


def conceptual_boxes_fields(
    mask: np.ndarray,
    location: str,
    *,
    min_pixels: int = 8,
    tight: bool = True,
) -> List[Dict[str, object]]:
    """SGSeg-Fig.4 field boxes: tight lesion CC per mentioned upper/middle/lower×side."""
    bin_m = _binarize(mask)
    h, w = bin_m.shape
    rows = np.array_split(np.arange(h), 3)
    left_cols, right_cols = _lung_halves(w)
    parsed = parse_field_location(location)
    boxes: List[Dict[str, object]] = []
    for side, cols in (("left", left_cols), ("right", right_cols)):
        fields = parsed.get(side) or []
        if not fields:
            continue
        use = list(FIELDS) if fields == ["all"] else [f for f in FIELDS if f in fields]
        for lv in use:
            ri = FIELDS.index(lv)
            r = rows[ri]
            patch = bin_m[np.ix_(r, cols)]
            if float(patch.sum()) < min_pixels:
                continue
            use_patch = _largest_cc_mask(patch, min_pixels=min_pixels) if tight else patch
            if float(use_patch.sum()) < min_pixels:
                use_patch = patch
            bb = _bbox_from_mask(
                use_patch, int(r[0]), int(cols[0]), full_h=h, full_w=w
            )
            if bb is None:
                continue
            boxes.append(
                {
                    "keyword": lv,
                    "side": side,
                    "zone": f"{lv} {side} lung",
                    "bbox": bb,
                    "empty": False,
                }
            )
    return boxes


def conceptual_boxes_bands(
    mask: np.ndarray,
    location_fields: str,
    *,
    lung: Optional[np.ndarray] = None,
    min_pixels: int = 8,
    min_frac: float = 0.03,
    min_mean: float = 0.006,
    only_zones: Optional[Sequence[str]] = None,
    tight: bool = True,
    fine_grid: bool = False,
) -> List[Dict[str, object]]:
    """Band boxes — same style as :func:`conceptual_boxes_fields`.

    CXAS/lung silhouette thirds when ``lung`` given, else inset half →
    **tight lesion CC box** inside each occupied belt.
    """
    _ = fine_grid
    bin_m = _binarize(mask)
    h, w = bin_m.shape
    parsed = parse_field_location(location_fields)
    allow = set(only_zones) if only_zones is not None else None
    boxes: List[Dict[str, object]] = []

    lung_m = _binarize(lung) if lung is not None else None
    for side in ("left", "right"):
        fields = parsed.get(side) or []
        if not fields:
            continue
        row_support = _field_row_indices(h, fields)
        if lung_m is not None:
            cols = _side_lung_cols(lung_m, side, row_idx=None)
        else:
            cols = _side_band_cols(w, side)
        slices = _band_slices_for_side(cols, side)
        region = bin_m[np.ix_(row_support, cols)]
        total = float(region.sum()) + 1e-6
        if total < min_pixels:
            continue
        for bd in BANDS:
            zone = f"{bd} {side} lung"
            if allow is not None and zone not in allow:
                continue
            c = slices[bd]
            band_m = np.zeros((h, w), dtype=np.float32)
            band_m[np.ix_(row_support, c)] = bin_m[np.ix_(row_support, c)]
            if float(band_m.sum()) < min_pixels:
                continue
            patch = bin_m[np.ix_(row_support, c)]
            if not _occupy(patch, total, min_frac=min_frac, min_mean=min_mean):
                continue
            use = _largest_cc_mask(band_m, min_pixels=min_pixels) if tight else band_m
            if float(use.sum()) < min_pixels:
                use = band_m
            bb = _bbox_from_mask(use, 0, 0, pad=1, full_h=h, full_w=w)
            if bb is None:
                continue
            x0, y0, x1, y1 = bb
            # keep inside this belt; shrink width vs fields (~55% of belt)
            x0 = max(x0, int(c[0]))
            x1 = min(x1, int(c[-1]) + 1)
            belt_w = max(1, int(c[-1]) - int(c[0]) + 1)
            target_w = max(8, int(round(belt_w * 0.55)))
            if (x1 - x0) > target_w:
                ys, xs = np.where(use > 0)
                cx = float(xs.mean()) if xs.size else 0.5 * (x0 + x1)
                x0 = int(round(cx - target_w / 2))
                x1 = x0 + target_w
                x0 = max(int(c[0]), x0)
                x1 = min(int(c[-1]) + 1, x1)
                if x1 - x0 < target_w:
                    if x0 == int(c[0]):
                        x1 = min(int(c[-1]) + 1, x0 + target_w)
                    else:
                        x0 = max(int(c[0]), x1 - target_w)
            boxes.append(
                {
                    "keyword": bd,
                    "side": side,
                    "zone": zone,
                    "bbox": (x0, y0, x1, y1),
                    "empty": False,
                }
            )
    return boxes
