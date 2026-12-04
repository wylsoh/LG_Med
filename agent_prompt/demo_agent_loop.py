#!/usr/bin/env python3
"""Dry-run: visual cues → prompt agent → feedback refine.

Examples:
  python3 demo_agent_loop.py
  python3 demo_agent_loop.py --profile left --rounds 2
  python3 demo_agent_loop.py --backend openai   # needs OPENAI_API_KEY

This demo does NOT require torch / LanGuide weights.
To plug the real segmentor later, pass a segment_fn into AgentPromptLoop
(see agent_prompt/langguide_bridge.py).
"""

from __future__ import annotations

import argparse
import json
import sys

from agent_prompt.loop import AgentPromptLoop, LoopConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="Agent prompt self-refine demo")
    parser.add_argument(
        "--profile",
        default="bilateral",
        choices=["bilateral", "left", "right", "sparse"],
        help="mock visual cue profile when no image is loaded",
    )
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--backend", default="rule", choices=["rule", "openai"])
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--json", action="store_true", help="print full JSON result")
    parser.add_argument(
        "--bad-init",
        action="store_true",
        help="start from an intentionally wrong prompt to demo refine",
    )
    args = parser.parse_args()

    bad = (
        "Unilateral pulmonary infection, one infected area, upper right lung."
        if args.bad_init
        else None
    )

    loop = AgentPromptLoop(
        LoopConfig(
            max_rounds=args.rounds,
            backend=args.backend,
            model=args.model,
            mock_profile=args.profile,
            use_pseudo_mask=True,
            stop_when_ok=True,
        )
    )
    result = loop.run(mock_profile=args.profile, initial_prompt=bad)

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0

    print("=== Agent Prompt Loop Demo ===")
    print(f"backend={args.backend}  profile={args.profile}")
    print(f"cues: {result.cues.as_agent_context()}")
    print()
    for step in result.history:
        fb = step.feedback
        print(f"[round {step.round_idx}] prompt: {step.prompt.raw}")
        print(f"  rationale: {step.prompt.rationale}")
        print(
            "  feedback: "
            f"ok={fb.get('ok')} "
            f"loc_mis={fb.get('location_mismatch')} "
            f"count_mis={fb.get('count_mismatch')} "
            f"lat_mis={fb.get('laterality_mismatch')}"
        )
        print(
            f"  mask_zones={fb.get('mask_zones')}  mask_count={fb.get('mask_count')}  "
            f"mask_lat={fb.get('mask_laterality')}"
        )
        print()
    print(f"FINAL PROMPT: {result.final_prompt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
