#!/usr/bin/env python3
"""Generate self-supervised refined prompts via draft → segment → refine.

Feedback comes from a frozen LanGuide checkpoint's predicted mask (not GT text /
GT-mask oracle). Writes Image,Description CSVs for training / eval.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_gray(path: Path, size: int = 224) -> np.ndarray:
    im = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--split",
        choices=("train", "test", "both"),
        default="both",
        help="Which CSV split(s) to process",
    )
    ap.add_argument(
        "--prompt-csv-dir",
        default="../autodl-tmp/data/QaTa-COV19-v2/prompt",
        help="Directory with train.csv / test.csv (original QaTa prompts)",
    )
    ap.add_argument(
        "--train-root",
        default="../autodl-tmp/data/QaTa-COV19-v2/Train",
    )
    ap.add_argument(
        "--test-root",
        default="../autodl-tmp/data/QaTa-COV19-v2/Test",
    )
    ap.add_argument("--ckpt", default="./save_model/base_best.ckpt")
    ap.add_argument(
        "--bert-type", default="./lib/BiomedVLP-CXR-BERT-specialized"
    )
    ap.add_argument("--vision-type", default="./lib/convnext-tiny-224")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="0 = all rows")
    ap.add_argument(
        "--out-dir",
        default="./data/qata_prompt_enriched",
        help="Write train_ssl.csv / test_ssl.csv here",
    )
    ap.add_argument(
        "--report",
        default="./data/qata_prompt_enriched/ssl_prompt_report.json",
    )
    args = ap.parse_args()

    os.chdir(ROOT)

    import torch

    from agent_prompt.langguide_bridge import build_segment_fn
    from agent_prompt.loop import AgentPromptLoop, LoopConfig
    from agent_prompt.metrics import score_prompt

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA unavailable → cpu", flush=True)
        device = "cpu"

    print(f"Loading segment_fn from {args.ckpt} on {device}", flush=True)
    seg = build_segment_fn(
        checkpoint=args.ckpt,
        bert_type=args.bert_type,
        vision_type=args.vision_type,
        device=device,
    )
    loop = AgentPromptLoop(
        LoopConfig(
            max_rounds=args.rounds,
            backend="rule",
            use_pseudo_mask=False,
            stop_when_ok=True,
            stop_on_primary_ok=True,
            quantity_abs_tol=2,
        ),
        segment_fn=seg,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_dir = Path(args.prompt_csv_dir)

    splits: List[str] = []
    if args.split in ("train", "both"):
        splits.append("train")
    if args.split in ("test", "both"):
        splits.append("test")

    report: Dict[str, Any] = {
        "ckpt": args.ckpt,
        "device": device,
        "rounds": args.rounds,
        "splits": {},
    }

    for split in splits:
        csv_path = csv_dir / f"{split}.csv"
        root = Path(args.train_root if split == "train" else args.test_root)
        df = pd.read_csv(csv_path)
        n = len(df) if not args.limit else min(args.limit, len(df))
        print(f"=== {split}: n={n} / {len(df)} ===", flush=True)

        rows: List[Dict[str, str]] = []
        slot_scores: List[float] = []
        loc_scores: List[float] = []
        examples: List[Dict[str, Any]] = []

        for i in range(n):
            name = str(df.iloc[i]["Image"])
            orig = str(df.iloc[i]["Description"])
            img_name = name.replace("mask_", "", 1)
            img_path = root / "Images" / img_name
            if not img_path.is_file():
                # some CSVs already store non-mask_ names
                img_path = root / "Images" / name
            image = _load_gray(img_path)

            # Seed draft from visual cues only (no GT text) for self-supervision
            result = loop.run(image)
            final = result.final_prompt
            rows.append({"Image": name, "Description": final})

            try:
                sc = score_prompt(final, orig)
                slot_scores.append(float(sc.slot_macro_acc))
                loc_scores.append(float(sc.location_jaccard))
            except Exception:  # noqa: BLE001
                pass

            if len(examples) < 8:
                examples.append(
                    {
                        "image": name,
                        "original": orig,
                        "ssl": final,
                        "history_len": len(result.history),
                        "last_feedback": result.history[-1].feedback if result.history else {},
                    }
                )

            if (i + 1) % 50 == 0 or i + 1 == n:
                print(f"  [{split}] {i + 1}/{n}", flush=True)

        out_csv = out_dir / f"{split}_ssl.csv"
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"Wrote {out_csv} ({len(rows)} rows)", flush=True)

        report["splits"][split] = {
            "n": n,
            "out_csv": str(out_csv),
            "slot_macro_vs_orig_mean": float(np.mean(slot_scores)) if slot_scores else None,
            "loc_jaccard_vs_orig_mean": float(np.mean(loc_scores)) if loc_scores else None,
            "examples": examples,
        }

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote report {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
