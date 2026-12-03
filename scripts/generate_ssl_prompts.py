#!/usr/bin/env python3
"""Generate SSL training prompts: segment-first → mask caption → quality gate.

v1 (failed): weak intensity cues → draft → segment(draft) → refine-to-pred-mask
  → locked in wrong laterality / middle-left bias / token overflow.

v2 (this file):
  1) Segment with a fixed empty/generic prompt (no cue draft; less text leakage).
  2) Caption the predicted mask with ``prompts_from_mask`` (same as mask-classic).
  3) QC vs mask-classic (nature + loc Jaccard) + internal checks + token ≤24.
  4) Fail → fall back to original Description (keep sample; do not poison labels).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EMPTY_GENERIC = (
    "Unilateral pulmonary infection, one infected area, unspecified lung."
)


def _load_gray(path: Path, size: int = 224) -> np.ndarray:
    im = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)


def _token_len(tokenizer, text: str) -> int:
    return len(
        tokenizer(
            str(text),
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
        )["input_ids"]
    )


def _qc_prompt(
    candidate: str,
    *,
    classic: Optional[str],
    area_ratio: float,
    laterality: str,
    zones: List[str],
    tokenizer,
    min_loc_jaccard: float,
    max_tokens: int,
    min_area_ratio: float,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Return (pass, reasons, details)."""
    from agent_prompt.metrics import score_prompt
    from agent_prompt.feedback import _laterality_from_nature, _zones_from_location
    from agent_prompt.prompt_agent import parse_prompt

    reasons: List[str] = []
    details: Dict[str, Any] = {}

    if area_ratio < min_area_ratio or not zones:
        reasons.append("empty_or_tiny_mask")

    if laterality == "uncertain":
        reasons.append("uncertain_laterality")

    # Internal consistency: nature ↔ zones
    draft = parse_prompt(candidate)
    pred_lat = _laterality_from_nature(draft.nature)
    pred_zones = _zones_from_location(draft.location)
    left = any("left" in z for z in pred_zones)
    right = any("right" in z for z in pred_zones)
    if pred_lat == "bilateral" and not (left and right):
        reasons.append("nature_zone_inconsistent")
    if pred_lat == "unilateral" and left and right:
        reasons.append("nature_zone_inconsistent")

    n_tok = _token_len(tokenizer, candidate)
    details["n_tokens"] = n_tok
    if n_tok > max_tokens:
        reasons.append(f"token_len>{max_tokens}")

    details["nature_vs_classic"] = None
    details["loc_jaccard_vs_classic"] = None
    if classic:
        sc = score_prompt(candidate, classic)
        details["nature_vs_classic"] = float(sc.nature_acc)
        details["loc_jaccard_vs_classic"] = float(sc.location_jaccard)
        if sc.nature_acc < 1.0:
            reasons.append("nature_ne_classic")
        if sc.location_jaccard < min_loc_jaccard:
            reasons.append(f"locJ<{min_loc_jaccard}")

    return (len(reasons) == 0), reasons, details


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("train", "test", "both"), default="both")
    ap.add_argument(
        "--prompt-csv-dir",
        default="../autodl-tmp/data/QaTa-COV19-v2/prompt",
    )
    ap.add_argument(
        "--enriched-csv-dir",
        default="./data/qata_prompt_enriched",
        help="Dir with {train,test}.csv containing Description_mask_classic",
    )
    ap.add_argument("--train-root", default="../autodl-tmp/data/QaTa-COV19-v2/Train")
    ap.add_argument("--test-root", default="../autodl-tmp/data/QaTa-COV19-v2/Test")
    ap.add_argument("--ckpt", default="./save_model/base_best.ckpt")
    ap.add_argument("--bert-type", default="./lib/BiomedVLP-CXR-BERT-specialized")
    ap.add_argument("--vision-type", default="./lib/convnext-tiny-224")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed-prompt", default=EMPTY_GENERIC)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default="./data/qata_prompt_enriched")
    ap.add_argument(
        "--report",
        default="./data/qata_prompt_enriched/ssl_prompt_report.json",
    )
    ap.add_argument("--min-loc-jaccard", type=float, default=0.5)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--min-area-ratio", type=float, default=1e-4)
    ap.add_argument(
        "--fallback",
        choices=("original", "classic"),
        default="original",
        help="Label used when QC rejects the predicted-mask caption",
    )
    ap.add_argument(
        "--backup-suffix",
        default="_v0",
        help="If train_ssl.csv exists, copy to train_ssl{suffix}.csv before overwrite",
    )
    args = ap.parse_args()

    os.chdir(ROOT)

    import torch
    from transformers import AutoTokenizer

    from agent_prompt.langguide_bridge import build_segment_fn
    from agent_prompt.rich_prompts import prompts_from_mask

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
    tokenizer = AutoTokenizer.from_pretrained(
        args.bert_type, trust_remote_code=True, local_files_only=True
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_dir = Path(args.prompt_csv_dir)
    enriched_dir = Path(args.enriched_csv_dir)

    # Backup previous SSL CSVs once
    if args.backup_suffix:
        for split_name in ("train", "test"):
            src = out_dir / f"{split_name}_ssl.csv"
            dst = out_dir / f"{split_name}_ssl{args.backup_suffix}.csv"
            if src.is_file() and not dst.is_file():
                dst.write_bytes(src.read_bytes())
                print(f"Backed up {src} → {dst}", flush=True)

    splits: List[str] = []
    if args.split in ("train", "both"):
        splits.append("train")
    if args.split in ("test", "both"):
        splits.append("test")

    report: Dict[str, Any] = {
        "version": 2,
        "method": "segment_empty→prompts_from_mask→QC",
        "ckpt": args.ckpt,
        "device": device,
        "seed_prompt": args.seed_prompt,
        "min_loc_jaccard": args.min_loc_jaccard,
        "max_tokens": args.max_tokens,
        "fallback": args.fallback,
        "splits": {},
    }

    for split in splits:
        csv_path = csv_dir / f"{split}.csv"
        root = Path(args.train_root if split == "train" else args.test_root)
        df = pd.read_csv(csv_path)
        n = len(df) if not args.limit else min(args.limit, len(df))
        print(f"=== {split}: n={n} / {len(df)} ===", flush=True)

        # Optional classic column for QC
        classic_map: Dict[str, str] = {}
        enriched_path = enriched_dir / f"{split}.csv"
        if enriched_path.is_file():
            edf = pd.read_csv(enriched_path)
            if "Description_mask_classic" in edf.columns:
                classic_map = {
                    str(r["Image"]): str(r["Description_mask_classic"])
                    for _, r in edf.iterrows()
                }
                print(f"  QC reference: {len(classic_map)} classic prompts", flush=True)
            else:
                print("  WARN: enriched CSV has no Description_mask_classic", flush=True)
        else:
            print(f"  WARN: missing {enriched_path}; QC skips classic checks", flush=True)

        rows: List[Dict[str, str]] = []
        accept_flags: List[bool] = []
        fail_reason_counts: Dict[str, int] = {}
        examples: List[Dict[str, Any]] = []
        loc_pass: List[float] = []
        nature_pass: List[float] = []

        for i in range(n):
            name = str(df.iloc[i]["Image"])
            orig = str(df.iloc[i]["Description"])
            classic = classic_map.get(name)

            img_name = name.replace("mask_", "", 1)
            img_path = root / "Images" / img_name
            if not img_path.is_file():
                img_path = root / "Images" / name
            image = _load_gray(img_path)

            # 1) segment with empty/generic (no cue draft)
            pred_mask = seg(image, args.seed_prompt)

            # 2) caption predicted mask
            bundle = prompts_from_mask(pred_mask)
            candidate = bundle.classic

            # 3) QC
            ok, reasons, details = _qc_prompt(
                candidate,
                classic=classic,
                area_ratio=bundle.area_ratio,
                laterality=bundle.laterality,
                zones=list(bundle.zones),
                tokenizer=tokenizer,
                min_loc_jaccard=args.min_loc_jaccard,
                max_tokens=args.max_tokens,
                min_area_ratio=args.min_area_ratio,
            )

            if ok:
                final = candidate
                accept_flags.append(True)
                if details.get("loc_jaccard_vs_classic") is not None:
                    loc_pass.append(float(details["loc_jaccard_vs_classic"]))
                    nature_pass.append(float(details["nature_vs_classic"]))
            else:
                accept_flags.append(False)
                for r in reasons:
                    fail_reason_counts[r] = fail_reason_counts.get(r, 0) + 1
                if args.fallback == "classic" and classic:
                    final = classic
                else:
                    final = orig

            rows.append({"Image": name, "Description": final})

            if len(examples) < 10:
                examples.append(
                    {
                        "image": name,
                        "original": orig,
                        "classic": classic,
                        "ssl_candidate": candidate,
                        "final": final,
                        "accepted": ok,
                        "reasons": reasons,
                        "pred_zones": bundle.zones,
                        "pred_laterality": bundle.laterality,
                        "area_ratio": round(bundle.area_ratio, 5),
                        "details": details,
                    }
                )

            if (i + 1) % 50 == 0 or i + 1 == n:
                acc = float(np.mean(accept_flags)) if accept_flags else 0.0
                print(
                    f"  [{split}] {i + 1}/{n} accept_rate={acc:.3f}",
                    flush=True,
                )

        out_csv = out_dir / f"{split}_ssl.csv"
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"Wrote {out_csv} ({len(rows)} rows)", flush=True)

        accept_rate = float(np.mean(accept_flags)) if accept_flags else 0.0
        report["splits"][split] = {
            "n": n,
            "out_csv": str(out_csv),
            "accept_rate": accept_rate,
            "n_accepted": int(sum(accept_flags)),
            "n_fallback": int(n - sum(accept_flags)),
            "fail_reason_counts": fail_reason_counts,
            "accepted_locJ_vs_classic_mean": float(np.mean(loc_pass)) if loc_pass else None,
            "accepted_nature_vs_classic_mean": float(np.mean(nature_pass))
            if nature_pass
            else None,
            "examples": examples,
        }

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote report {report_path}", flush=True)

    for sp, info in report["splits"].items():
        print(
            f"[summary] {sp}: accept={info['accept_rate']:.3f} "
            f"({info['n_accepted']}/{info['n']}) fallback={info['n_fallback']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
