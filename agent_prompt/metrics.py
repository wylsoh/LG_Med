"""Evaluation metrics for generated prompts and (proxy) segmentation benefit."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .feedback import _count_from_quantity, _laterality_from_nature, _zones_from_location
from .prompt_agent import PromptDraft, parse_prompt


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _f1(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    prec = len(a & b) / len(a)
    rec = len(a & b) / len(b)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


@dataclass
class PromptScores:
    exact_match: float
    nature_acc: float
    quantity_acc: float
    location_jaccard: float
    location_f1: float
    slot_macro_acc: float  # mean of nature/quantity/location_exactish
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


def score_prompt(pred: str, gt: str) -> PromptScores:
    """Score one generated prompt against GT Description."""
    p = parse_prompt(pred)
    g = parse_prompt(gt)

    p_lat = _laterality_from_nature(p.nature)
    g_lat = _laterality_from_nature(g.nature)
    nature_acc = 1.0 if p_lat == g_lat and p_lat != "uncertain" else 0.0

    p_n = _count_from_quantity(p.quantity)
    g_n = _count_from_quantity(g.quantity)
    quantity_acc = 1.0 if (p_n is not None and g_n is not None and p_n == g_n) else 0.0

    p_z = set(_zones_from_location(p.location))
    g_z = set(_zones_from_location(g.location))
    loc_j = _jaccard(p_z, g_z)
    loc_f1 = _f1(p_z, g_z)
    # location "exactish": jaccard == 1
    loc_exact = 1.0 if loc_j == 1.0 else 0.0

    exact = 1.0 if p.raw.strip().lower() == g.raw.strip().lower() else 0.0
    slot_macro = (nature_acc + quantity_acc + loc_exact) / 3.0

    return PromptScores(
        exact_match=exact,
        nature_acc=nature_acc,
        quantity_acc=quantity_acc,
        location_jaccard=loc_j,
        location_f1=loc_f1,
        slot_macro_acc=slot_macro,
        details={
            "pred": p.raw,
            "gt": g.raw,
            "pred_zones": sorted(p_z),
            "gt_zones": sorted(g_z),
            "pred_count": p_n,
            "gt_count": g_n,
            "pred_lat": p_lat,
            "gt_lat": g_lat,
        },
    )


def aggregate_prompt_scores(scores: Sequence[PromptScores]) -> Dict[str, float]:
    if not scores:
        return {
            "n": 0,
            "exact_match": 0.0,
            "nature_acc": 0.0,
            "quantity_acc": 0.0,
            "location_jaccard": 0.0,
            "location_f1": 0.0,
            "slot_macro_acc": 0.0,
        }
    keys = [
        "exact_match",
        "nature_acc",
        "quantity_acc",
        "location_jaccard",
        "location_f1",
        "slot_macro_acc",
    ]
    out = {"n": float(len(scores))}
    for k in keys:
        out[k] = float(np.mean([getattr(s, k) for s in scores]))
    return out


def dice_binary(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-6) -> float:
    p = (np.asarray(pred) > 0.5).astype(np.float32).ravel()
    g = (np.asarray(gt) > 0.5).astype(np.float32).ravel()
    inter = (p * g).sum()
    return float((2 * inter + eps) / (p.sum() + g.sum() + eps))


def iou_binary(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-6) -> float:
    p = (np.asarray(pred) > 0.5).astype(np.float32).ravel()
    g = (np.asarray(gt) > 0.5).astype(np.float32).ravel()
    inter = (p * g).sum()
    union = p.sum() + g.sum() - inter
    return float((inter + eps) / (union + eps))


def paint_prompt_mask(prompt: str, size: int = 224) -> np.ndarray:
    """Deterministic text→mask painter (proxy segmentor that follows the prompt).

    Used to answer: if a model obeyed the text, would a better prompt yield
    higher Dice against GT? This is an upper-bound style probe for text utility.
    """
    from .feedback import synthesize_pseudo_mask_from_cues
    from .features import VisualCues

    d = parse_prompt(prompt)
    zones = _zones_from_location(d.location)
    n = _count_from_quantity(d.quantity) or max(1, len(zones))
    lat = _laterality_from_nature(d.nature)
    # Paint by location phrases. Quantity is scored separately in prompt metrics;
    # QaTa often says "two infected areas" while listing "all left/right lung".
    active = zones or (
        ["middle left lung"] if lat != "bilateral" else ["upper left lung", "lower right lung"]
    )
    cues = VisualCues(
        active_zones=active,
        zone_scores={z: 1.0 for z in active},
        n_hotspots=n,
        laterality=lat if lat != "uncertain" else "unilateral",
        intensity_mean=0.5,
        notes=["painted_from_prompt"],
    )
    return synthesize_pseudo_mask_from_cues(cues, size=size)


def paint_gt_mask_from_description(gt_text: str, size: int = 224) -> np.ndarray:
    return paint_prompt_mask(gt_text, size=size)


@dataclass
class SegConditionResult:
    name: str
    dice_mean: float
    iou_mean: float
    n: int
    prompt_metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def summarize_condition(
    name: str,
    dices: Sequence[float],
    ious: Sequence[float],
    prompt_scores: Optional[Sequence[PromptScores]] = None,
) -> SegConditionResult:
    pm = aggregate_prompt_scores(list(prompt_scores)) if prompt_scores else {}
    return SegConditionResult(
        name=name,
        dice_mean=float(np.mean(dices)) if len(dices) else 0.0,
        iou_mean=float(np.mean(ious)) if len(ious) else 0.0,
        n=len(dices),
        prompt_metrics=pm,
    )
