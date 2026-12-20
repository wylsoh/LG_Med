#!/usr/bin/env python3
"""Exp5 acceptance gates — read controllability + loc-shuffle JSONs.

Pass if ALL of:
  1) Neg empty-acc (neg0 and neg1) >= 0.95
  2) cross_prompt_iou_mean < 0.92   (not TEXT_COLLAPSE)
  3) failure_rate <= 0.55
  4) loc-shuffle ΔDice (ok-bad) >= 0.10
  5) loc-shuffle IoU(ok,bad) <= 0.70
  6) official location Dice (if provided) >= 0.890
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(p: str | None):
    if not p:
        return None
    return json.loads(Path(p).read_text())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--controllability", required=True)
    ap.add_argument("--loc_shuffle", required=True)
    ap.add_argument("--families", default=None, help="optional textfix_*_families.json")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    c = load(args.controllability)
    s = load(args.loc_shuffle)
    f = load(args.families)

    neg = c.get("neg_eval") or {}
    checks = [
        ("neg0>=0.95", float(neg.get("empty_acc_neg0") or 0) >= 0.95, neg.get("empty_acc_neg0")),
        ("neg1>=0.95", float(neg.get("empty_acc_neg1") or 0) >= 0.95, neg.get("empty_acc_neg1")),
        ("crossIoU<0.92", float(c.get("cross_prompt_iou_mean") or 1) < 0.92, c.get("cross_prompt_iou_mean")),
        ("fail<=0.55", float(c.get("failure_rate") or 1) <= 0.55, c.get("failure_rate")),
        ("ΔDice>=0.10", float(s.get("delta_dice_ok_minus_bad") or 0) >= 0.10, s.get("delta_dice_ok_minus_bad")),
        ("IoU(ok,bad)<=0.70", float(s.get("mask_iou_ok_bad_mean") or 1) <= 0.70, s.get("mask_iou_ok_bad_mean")),
    ]
    if f is not None:
        dice = (f.get("overall") or {}).get("dice")
        checks.append(("official_dice>=0.890", float(dice or 0) >= 0.890, dice))

    print(f"=== Exp5 gates [{args.tag or Path(args.controllability).stem}] ===")
    ok_all = True
    for name, ok, val in checks:
        mark = "PASS" if ok else "FAIL"
        ok_all = ok_all and ok
        print(f"  [{mark}] {name:22} value={val}")
    print("OVERALL", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
