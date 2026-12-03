"""Prompt agent that drafts / refines QaTa-style infection prompts.

Backends:
  - rule: deterministic template fill from visual cues (always available)
  - openai: optional LLM rewrite/refine if OPENAI_API_KEY is set
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from .features import VisualCues


NUM_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}
WORD_TO_NUM = {v: k for k, v in NUM_WORDS.items()}


@dataclass
class PromptDraft:
    nature: str  # Bilateral / Unilateral pulmonary infection
    quantity: str  # e.g. two infected areas
    location: str  # e.g. upper left lung and lower right lung
    raw: str
    rationale: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compose_prompt(nature: str, quantity: str, location: str) -> str:
    nature = nature.strip().rstrip(",")
    quantity = quantity.strip().rstrip(",")
    location = location.strip().rstrip(".")
    return f"{nature}, {quantity}, {location}."


def parse_prompt(text: str) -> PromptDraft:
    """Best-effort parse of a three-part QaTa-style sentence."""
    t = text.strip()
    if t.endswith("."):
        t = t[:-1]
    parts = [p.strip() for p in t.split(",")]
    if len(parts) >= 3:
        nature, quantity, location = parts[0], parts[1], ", ".join(parts[2:])
    elif len(parts) == 2:
        nature, quantity, location = parts[0], parts[1], "unspecified lung"
    else:
        nature, quantity, location = (
            "Unilateral pulmonary infection",
            "one infected area",
            t or "unspecified lung",
        )
    return PromptDraft(
        nature=nature,
        quantity=quantity,
        location=location,
        raw=compose_prompt(nature, quantity, location),
    )


class PromptAgent:
    """Generate and refine structured infection prompts."""

    def __init__(
        self,
        backend: str = "rule",
        model: str = "gpt-4o-mini",
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        self.backend = backend
        self.model = model
        self.api_base = (api_base or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")

        if self.backend == "openai" and not self.api_key:
            # fall back silently so demos still run
            self.backend = "rule"

    def draft(self, cues: VisualCues) -> PromptDraft:
        if self.backend == "openai":
            try:
                return self._llm_draft(cues)
            except Exception as exc:  # noqa: BLE001
                draft = self._rule_draft(cues)
                draft.meta["llm_error"] = str(exc)
                draft.rationale += " | fallback=rule"
                return draft
        return self._rule_draft(cues)

    def refine(self, draft: PromptDraft, feedback: Dict[str, Any], cues: VisualCues) -> PromptDraft:
        if self.backend == "openai":
            try:
                return self._llm_refine(draft, feedback, cues)
            except Exception as exc:  # noqa: BLE001
                out = self._rule_refine(draft, feedback, cues)
                out.meta["llm_error"] = str(exc)
                return out
        return self._rule_refine(draft, feedback, cues)

    # ------------------------------------------------------------------ rule
    def _rule_draft(self, cues: VisualCues) -> PromptDraft:
        if cues.laterality == "bilateral":
            nature = "Bilateral pulmonary infection"
        else:
            nature = "Unilateral pulmonary infection"

        n = int(max(1, min(10, cues.n_hotspots)))
        word = NUM_WORDS.get(n, str(n))
        quantity = f"{word} infected area" if n == 1 else f"{word} infected areas"
        location = " and ".join(cues.active_zones) if cues.active_zones else "unspecified lung"
        raw = compose_prompt(nature, quantity, location)
        return PromptDraft(
            nature=nature,
            quantity=quantity,
            location=location,
            raw=raw,
            rationale="rule: fill nature/quantity/location from visual cues",
            meta={"backend": "rule", "cues": cues.to_dict()},
        )

    def _rule_refine(self, draft: PromptDraft, feedback: Dict[str, Any], cues: VisualCues) -> PromptDraft:
        """Prefer laterality/location fixes; only rewrite quantity on severe mismatch."""
        nature = draft.nature
        quantity = draft.quantity
        location = draft.location
        notes: List[str] = []

        # 1) laterality first
        if feedback.get("laterality_mismatch"):
            obs = feedback.get("mask_laterality") or cues.laterality
            nature = (
                "Bilateral pulmonary infection"
                if obs == "bilateral"
                else "Unilateral pulmonary infection"
            )
            notes.append(f"fix_nature→{obs}")

        # 2) location / zones from mask (or cues)
        if feedback.get("location_mismatch"):
            zones = feedback.get("mask_zones") or cues.active_zones
            if zones:
                location = " and ".join(zones)
                notes.append("fix_location←mask_zones")

        # 3) quantity only when flagged (tol handled in build_feedback)
        if feedback.get("count_mismatch"):
            n = int(feedback.get("mask_count") or cues.n_hotspots or 1)
            n = max(1, min(10, n))
            word = NUM_WORDS.get(n, str(n))
            quantity = f"{word} infected area" if n == 1 else f"{word} infected areas"
            notes.append(f"fix_count→{n}")

        # Soft align location to cues only if still empty / unspecified
        if not notes and cues.active_zones:
            loc_l = location.lower()
            if "unspecified" in loc_l or not loc_l.strip():
                location = " and ".join(cues.active_zones)
                notes.append("align_location←cues")

        # 4) optional size clause from mask QC (agent-assisted; numbers only if ok)
        size_phrase = feedback.get("size_phrase")
        size_ok = bool(feedback.get("size_ok"))
        size_conf = float(feedback.get("size_confidence") or 0.0)
        used_size = False
        if size_ok and size_phrase and size_conf >= 0.55:
            from .lesion_size import fit_sized_prompt

            raw, used_size = fit_sized_prompt(nature, quantity, location, size_phrase)
            if used_size:
                # keep quantity slot text in sync with composed sentence
                from .lesion_size import inject_size_into_quantity

                quantity = inject_size_into_quantity(quantity, size_phrase)
                notes.append(f"add_size←{size_phrase}")
            else:
                raw = compose_prompt(nature, quantity, location)
                notes.append("size_dropped_token_budget")
        else:
            raw = compose_prompt(nature, quantity, location)

        return PromptDraft(
            nature=nature,
            quantity=quantity,
            location=location,
            raw=raw,
            rationale="rule_refine: " + (", ".join(notes) if notes else "no_change"),
            meta={
                "backend": "rule",
                "feedback": feedback,
                "size_injected": used_size,
            },
        )

    # ------------------------------------------------------------------ llm
    def _llm_draft(self, cues: VisualCues) -> PromptDraft:
        system = (
            "You write short COVID infection text prompts for chest X-ray segmentation. "
            "Output MUST be exactly one English sentence with three comma-separated parts: "
            "(1) Bilateral/Unilateral pulmonary infection, "
            "(2) N infected area(s) with N in words one..six, "
            "(3) lung zone list joined by 'and' using only: "
            "upper/middle/lower left/right lung. "
            "Return JSON: {\"prompt\": \"...\", \"rationale\": \"...\"}."
        )
        user = f"Visual cues:\n{cues.as_agent_context()}\nWrite the prompt."
        data = self._chat_json(system, user)
        prompt = data.get("prompt") or data.get("raw") or ""
        draft = parse_prompt(prompt)
        draft.rationale = data.get("rationale", "llm_draft")
        draft.meta = {"backend": "openai", "model": self.model, "cues": cues.to_dict()}
        return draft

    def _llm_refine(self, draft: PromptDraft, feedback: Dict[str, Any], cues: VisualCues) -> PromptDraft:
        system = (
            "You refine a COVID infection segmentation prompt. "
            "Keep the same three-part template. "
            "Priority: fix laterality and lung-zone location first; "
            "only change the quantity clause when feedback.count_mismatch is true. "
            "Return JSON: {\"prompt\": \"...\", \"rationale\": \"...\"}."
        )
        user = (
            f"Current prompt: {draft.raw}\n"
            f"Feedback: {json.dumps(feedback, ensure_ascii=False)}\n"
            f"Visual cues: {cues.as_agent_context()}"
        )
        data = self._chat_json(system, user)
        prompt = data.get("prompt") or draft.raw
        out = parse_prompt(prompt)
        out.rationale = data.get("rationale", "llm_refine")
        out.meta = {"backend": "openai", "model": self.model, "feedback": feedback}
        return out

    def _chat_json(self, system: str, user: str) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        # tolerate fenced json
        content = content.strip()
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\n?", "", content)
            content = re.sub(r"\n?```$", "", content)
        return json.loads(content)
