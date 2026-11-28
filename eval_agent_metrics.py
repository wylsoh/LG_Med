#!/usr/bin/env python3
"""Evaluate prompt accuracy and proxy segmentation benefit of the agent loop.

Prompt metrics (vs GT Description):
  - exact_match, nature_acc, quantity_acc, location_jaccard/f1, slot_macro_acc

Proxy segmentation (text-following painter → Dice/IoU vs GT-painted mask):
  - empty / bad_init / agent_draft / agent_refined / gt_oracle

Usage:
  python3 eval_agent_metrics.py \\
    --csv data/qata_prompt/test.csv --limit 500 --seed 0 \\
    --out agent_prompt/runs/eval_metrics.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from agent_prompt.cues_from_text import cues_from_description, perturb_cues
from agent_prompt.feedback import build_feedback, synthesize_pseudo_mask_from_cues
from agent_prompt.loop import AgentPromptLoop, LoopConfig
from agent_prompt.metrics import (
    aggregate_prompt_scores,
    dice_binary,
    iou_binary,
    paint_prompt_mask,
    score_prompt,
    summarize_condition,
)
from agent_prompt.prompt_agent import PromptAgent, compose_prompt


BAD_INIT = "Unilateral pulmonary infection, one infected area, upper right lung."


def load_rows(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            # support Image/Description or Image/text
            desc = r.get("Description") or r.get("text") or r.get("description")
            img = r.get("Image") or r.get("image")
            if not desc:
                continue
            rows.append({"Image": img or "", "Description": desc.strip()})
        return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="CSV with Image + Description columns")
    ap.add_argument("--limit", type=int, default=0, help="0 = all rows")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--severity", default="medium", choices=["light", "medium", "heavy"])
    ap.add_argument("--backend", default="rule", choices=["rule", "openai"])
    ap.add_argument("--out", default="agent_prompt/runs/eval_metrics.json")
    ap.add_argument("--save-examples", type=int, default=8)
    args = ap.parse_args()

    rows = load_rows(Path(args.csv))
    rng = random.Random(args.seed)
    if args.limit and args.limit < len(rows):
        rows = rng.sample(rows, args.limit)

    agent = PromptAgent(backend=args.backend)
    loop = AgentPromptLoop(
        LoopConfig(max_rounds=args.rounds, backend=args.backend, use_pseudo_mask=True)
    )

    prompt_buckets = {
        "noisy_draft": [],
        "refined": [],
        "oracle_draft": [],  # cues from clean GT text (upper bound for rule agent)
        "bad_init": [],
    }
    seg_dices: Dict[str, List[float]] = defaultdict(list)
    seg_ious: Dict[str, List[float]] = defaultdict(list)
    examples = []

    for i, row in enumerate(rows):
        gt = row["Description"]
        gt_cues = cues_from_description(gt)
        noisy = perturb_cues(gt_cues, rng, severity=args.severity)
        gt_mask = paint_prompt_mask(gt)

        # --- prompts ---
        draft = agent.draft(noisy)
        # refine using feedback against GT geometry (oracle mask from GT cues)
        oracle_mask = synthesize_pseudo_mask_from_cues(gt_cues)
        fb = build_feedback(draft, noisy, mask=oracle_mask)
        refined = agent.refine(draft, fb, noisy)
        # second refine if still bad
        fb2 = build_feedback(refined, noisy, mask=oracle_mask)
        if not fb2.get("ok"):
            refined = agent.refine(refined, fb2, noisy)

        oracle_draft = agent.draft(gt_cues)

        for name, text in (
            ("noisy_draft", draft.raw),
            ("refined", refined.raw),
            ("oracle_draft", oracle_draft.raw),
            ("bad_init", BAD_INIT),
        ):
            prompt_buckets[name].append(score_prompt(text, gt))

        # --- proxy segmentation ---
        cond_prompts = {
            "empty_generic": "Unilateral pulmonary infection, one infected area, unspecified lung.",
            "bad_init": BAD_INIT,
            "agent_draft": draft.raw,
            "agent_refined": refined.raw,
            "gt_oracle": gt,
        }
        for cname, prompt in cond_prompts.items():
            pred = paint_prompt_mask(prompt)
            seg_dices[cname].append(dice_binary(pred, gt_mask))
            seg_ious[cname].append(iou_binary(pred, gt_mask))

        if len(examples) < args.save_examples:
            examples.append(
                {
                    "image": row["Image"],
                    "gt": gt,
                    "noisy_cues": noisy.as_agent_context(),
                    "draft": draft.raw,
                    "refined": refined.raw,
                    "draft_scores": score_prompt(draft.raw, gt).to_dict(),
                    "refined_scores": score_prompt(refined.raw, gt).to_dict(),
                    "dice": {
                        k: seg_dices[k][-1] for k in cond_prompts
                    },
                }
            )

        if (i + 1) % 200 == 0:
            print(f"processed {i+1}/{len(rows)}", file=sys.stderr)

    prompt_summary = {k: aggregate_prompt_scores(v) for k, v in prompt_buckets.items()}
    seg_summary = {
        k: summarize_condition(k, seg_dices[k], seg_ious[k]).to_dict()
        for k in seg_dices
    }

    # order seg conditions for readability
    order = ["empty_generic", "bad_init", "agent_draft", "agent_refined", "gt_oracle"]
    seg_ordered = {k: seg_summary[k] for k in order if k in seg_summary}

    out = {
        "config": {
            "csv": str(args.csv),
            "n": len(rows),
            "seed": args.seed,
            "severity": args.severity,
            "backend": args.backend,
            "rounds": args.rounds,
            "note": (
                "Segmentation Dice/IoU are PROXY metrics from a text→mask painter "
                "(not LanGuideMedSeg). They measure whether more accurate prompts "
                "would help a text-obedient segmentor. Prompt metrics compare "
                "generated text to GT Description."
            ),
        },
        "prompt_accuracy": prompt_summary,
        "proxy_segmentation": seg_ordered,
        "examples": examples,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # human-readable table
    print("=== Prompt accuracy (vs GT Description) ===")
    print(f"{'condition':<16} {'exact':>7} {'nature':>7} {'qty':>7} {'locJac':>7} {'slot':>7} {'n':>6}")
    for k, v in prompt_summary.items():
        print(
            f"{k:<16} {v['exact_match']:>7.3f} {v['nature_acc']:>7.3f} "
            f"{v['quantity_acc']:>7.3f} {v['location_jaccard']:>7.3f} "
            f"{v['slot_macro_acc']:>7.3f} {int(v['n']):>6}"
        )
    print()
    print("=== Proxy segmentation (painter Dice / IoU) ===")
    print(f"{'condition':<16} {'Dice':>7} {'IoU':>7} {'n':>6}")
    for k, v in seg_ordered.items():
        print(f"{k:<16} {v['dice_mean']:>7.3f} {v['iou_mean']:>7.3f} {v['n']:>6}")
    print()
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
