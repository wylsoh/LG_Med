"""Build VisualCues from a GT Description, and create noisy variants."""

from __future__ import annotations

import random
from typing import List

from .features import ZONES, VisualCues
from .feedback import _count_from_quantity, _laterality_from_nature, _zones_from_location
from .prompt_agent import parse_prompt


def cues_from_description(text: str) -> VisualCues:
    d = parse_prompt(text)
    zones = _zones_from_location(d.location)
    n = _count_from_quantity(d.quantity) or max(1, len(zones))
    lat = _laterality_from_nature(d.nature)
    if not zones:
        zones = ["middle left lung"] if lat != "bilateral" else [
            "upper left lung",
            "lower right lung",
        ]
    scores = {z: 0.05 for z in ZONES}
    for z in zones:
        scores[z] = 0.9
    return VisualCues(
        active_zones=list(zones),
        zone_scores=scores,
        n_hotspots=int(n),
        laterality=lat if lat != "uncertain" else "unilateral",
        intensity_mean=0.45,
        notes=["from_gt_text"],
    )


def perturb_cues(cues: VisualCues, rng: random.Random, severity: str = "medium") -> VisualCues:
    """Simulate imperfect feature extraction."""
    zones: List[str] = list(cues.active_zones)
    scores = dict(cues.zone_scores)
    n = cues.n_hotspots
    lat = cues.laterality
    notes = list(cues.notes) + [f"perturbed:{severity}"]

    if severity == "light":
        if zones and rng.random() < 0.5:
            # drop one zone
            drop = rng.choice(zones)
            zones = [z for z in zones if z != drop] or zones
            n = max(1, n - 1)
    elif severity == "heavy":
        # wrong side often
        if rng.random() < 0.7:
            lat = "unilateral" if lat == "bilateral" else "bilateral"
        zones = [rng.choice(list(ZONES))]
        n = 1
        scores = {z: 0.05 for z in ZONES}
        scores[zones[0]] = 0.8
    else:  # medium
        if zones and rng.random() < 0.6:
            # keep subset
            k = max(1, len(zones) // 2)
            zones = rng.sample(zones, k)
        if rng.random() < 0.4:
            n = max(1, n + rng.choice([-1, 1]))
        if rng.random() < 0.3:
            # inject a distractor zone
            extra = rng.choice([z for z in ZONES if z not in zones] or list(ZONES))
            zones = list(dict.fromkeys(zones + [extra]))
        if rng.random() < 0.25:
            lat = "unilateral" if cues.laterality == "bilateral" else cues.laterality

    for z in ZONES:
        scores[z] = 0.9 if z in zones else 0.08

    return VisualCues(
        active_zones=zones,
        zone_scores=scores,
        n_hotspots=int(max(1, n)),
        laterality=lat,
        intensity_mean=cues.intensity_mean,
        notes=notes,
    )
