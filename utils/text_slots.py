"""Split QaTa Description into nature / quantity / location slots."""

from __future__ import annotations

from typing import Dict, Tuple


def split_description(text: str) -> Tuple[str, str, str]:
    t = str(text or "").strip()
    if t.endswith("."):
        t = t[:-1]
    parts = [p.strip() for p in t.split(",")]
    if len(parts) >= 3:
        nature, quantity, location = parts[0], parts[1], ", ".join(parts[2:])
    elif len(parts) == 2:
        nature, quantity, location = parts[0], parts[1], "unspecified lung"
    elif len(parts) == 1 and parts[0]:
        # already a single slot (granularity CSVs)
        low = parts[0].lower()
        if "lung" in low:
            nature, quantity, location = (
                "Unilateral pulmonary infection",
                "one infected area",
                parts[0],
            )
        elif "infected" in low:
            nature, quantity, location = (
                "Unilateral pulmonary infection",
                parts[0],
                "unspecified lung",
            )
        else:
            nature, quantity, location = (
                parts[0],
                "one infected area",
                "unspecified lung",
            )
    else:
        nature, quantity, location = (
            "Unilateral pulmonary infection",
            "one infected area",
            "unspecified lung",
        )
    return nature, quantity, location


def slot_prompts(text: str) -> Dict[str, str]:
    nature, quantity, location = split_description(text)
    full = str(text or "").strip()
    if full and not full.endswith("."):
        full = full + "."
    return {
        "full": full
        if full
        else f"{nature}, {quantity}, {location}.",
        "nature": f"{nature}.",
        "quantity": f"{quantity}.",
        "location": f"{location.rstrip('.')}." ,
    }
