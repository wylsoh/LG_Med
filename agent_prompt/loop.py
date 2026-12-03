"""Closed loop: features → prompt agent → feedback → refine (1–N rounds)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .features import VisualCues, extract_visual_cues
from .feedback import build_feedback, synthesize_pseudo_mask_from_cues
from .prompt_agent import PromptAgent, PromptDraft, parse_prompt


MaskFn = Callable[[np.ndarray, str], np.ndarray]
"""Optional hook: (image, prompt) -> mask. Plug LanGuideMedSeg here later."""


@dataclass
class LoopConfig:
    max_rounds: int = 2
    backend: str = "rule"  # rule | openai
    model: str = "gpt-4o-mini"
    mock_profile: str = "bilateral"
    use_pseudo_mask: bool = True
    stop_when_ok: bool = True
    # Quantity mismatch only if |Δcount| >= this (passed to build_feedback)
    quantity_abs_tol: int = 2
    # Prefer primary_ok (lat+loc) when deciding early stop
    stop_on_primary_ok: bool = True


@dataclass
class LoopState:
    round_idx: int
    cues: Dict[str, Any]
    prompt: PromptDraft
    feedback: Dict[str, Any]
    mask_summary: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LoopResult:
    final_prompt: str
    history: List[LoopState]
    cues: VisualCues

    def to_dict(self) -> Dict[str, Any]:
        return {
            "final_prompt": self.final_prompt,
            "cues": self.cues.to_dict(),
            "history": [
                {
                    "round": s.round_idx,
                    "prompt": s.prompt.to_dict(),
                    "feedback": s.feedback,
                    "mask_summary": s.mask_summary,
                }
                for s in self.history
            ],
        }


class AgentPromptLoop:
    """Minimal self-refine loop for infection text prompts."""

    def __init__(self, config: Optional[LoopConfig] = None, segment_fn: Optional[MaskFn] = None):
        self.config = config or LoopConfig()
        self.segment_fn = segment_fn
        # Real segment_fn: do not fall back to pseudo mask unless explicitly requested
        if self.segment_fn is not None and self.config.use_pseudo_mask:
            self.config.use_pseudo_mask = False
        self.agent = PromptAgent(backend=self.config.backend, model=self.config.model)

    def run(
        self,
        image: Optional[np.ndarray] = None,
        *,
        mock_profile: Optional[str] = None,
        initial_prompt: Optional[str] = None,
    ) -> LoopResult:
        cues = extract_visual_cues(
            image,
            mock_profile=mock_profile or self.config.mock_profile,
        )
        if initial_prompt:
            draft = parse_prompt(initial_prompt)
            draft.rationale = "user_or_demo_initial_prompt"
            draft.meta["seed"] = "initial_prompt"
        else:
            draft = self.agent.draft(cues)
        history: List[LoopState] = []

        for r in range(self.config.max_rounds):
            mask = None
            mask_summary: Dict[str, Any] = {}
            if self.segment_fn is not None and image is not None:
                mask = self.segment_fn(image, draft.raw)
                mask_summary = {"source": "segment_fn", "shape": list(np.shape(mask))}
            elif self.config.use_pseudo_mask:
                mask = synthesize_pseudo_mask_from_cues(cues)
                mask_summary = {"source": "pseudo_from_cues"}

            feedback = build_feedback(
                draft,
                cues,
                mask=mask,
                quantity_abs_tol=self.config.quantity_abs_tol,
            )
            history.append(
                LoopState(
                    round_idx=r,
                    cues=cues.to_dict(),
                    prompt=draft,
                    feedback=feedback,
                    mask_summary=mask_summary,
                )
            )

            stop_ok = feedback.get("ok")
            if self.config.stop_on_primary_ok:
                stop_ok = bool(feedback.get("primary_ok", stop_ok))
            if self.config.stop_when_ok and stop_ok:
                break
            if r + 1 >= self.config.max_rounds:
                break
            draft = self.agent.refine(draft, feedback, cues)

        return LoopResult(final_prompt=draft.raw, history=history, cues=cues)
