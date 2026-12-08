#!/usr/bin/env python3
"""Write low-data pct comparison markdown with Dice in percent."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_ROOTS = [
    ROOT / "outputs" / "runs",
    Path("/root/autodl-tmp/LG_Med/runs"),
]


def _run_matches_abbr(run_dir: Path, abbr: str) -> bool:
    """Exact abbr match: '..._{abbr}' or '..._{abbr}_bs32' (not pct15 ⊂ pct15_rerun)."""
    import re

    return re.search(rf"_{re.escape(abbr)}(_bs\d+)?$", run_dir.name) is not None


def _load(abbr: str):
    cands = []
    for root in RUN_ROOTS:
        if not root.is_dir():
            continue
        for metrics in root.glob("*/eval/metrics.json"):
            if _run_matches_abbr(metrics.parent.parent, abbr):
                cands.append(metrics)
    if not cands:
        return None
    # prefer newest file that actually has test_dice
    cands = sorted(cands, key=lambda p: p.stat().st_mtime)
    for c in reversed(cands):
        m = json.loads(c.read_text())
        tm = m.get("test_metrics") or {}
        if tm.get("test_dice") is None:
            continue
        return {
            "acc": float(tm["test_acc"]),
            "dice": float(tm["test_dice"]),
            "jac": float(tm["test_MIoU"]),
            "path": str(c),
        }
    return None


def pct(x: float) -> str:
    return f"{100.0 * x:.2f}"


def write_pct10(out: Path) -> None:
    base = None
    for a in ("base_t4_pct10_rerun", "base_t4_pct10"):
        base = _load(a)
        if base:
            base_name = a
            break
    rows = []
    for a in ("gran_loc_pct10", "gran_full_pct10"):
        r = _load(a)
        if r:
            rows.append((a, r))
    lines = [
        "# pct10 · base vs improvements\n",
        "Protocol: subset_seed=42 · bs32 · train_data_pct=10 · test n=2113\n",
        "**Dice / ΔDice 单位：%（百分点）**\n\n",
        "| ID | Acc | Dice (%) | Jaccard | ΔDice (pp) |\n",
        "|----|----:|---------:|--------:|-----------:|\n",
    ]
    bd = None
    if base:
        bd = base["dice"]
        lines.append(
            f"| {base_name} | {base['acc']:.4f} | **{pct(bd)}** | {base['jac']:.4f} | 0 |\n"
        )
    for a, r in rows:
        dpp = 100.0 * (r["dice"] - bd) if bd is not None else float("nan")
        lines.append(
            f"| **{a}** | {r['acc']:.4f} | **{pct(r['dice'])}** | {r['jac']:.4f} | {dpp:+.2f} |\n"
        )
    out.write_text("".join(lines))
    print("wrote", out)


def write_pct15(out: Path) -> None:
    order = [
        "base_pct15",
        "base_t4_pct15",
        "gran_loc_pct15",
        "stage4_pct15",
        "gran_loc_pct15_rerun",
        "stage4_pct15_rerun",
        "stage4_loc_pct15",
    ]
    lines = [
        "# pct15 · gran_loc + stage4\n",
        "Protocol: subset_seed=42 · train_data_pct=15 · test n=2113\n",
        "stage4 warm-starts from `save_model/gran_full_best`（当前指向 pct25 canonical）。\n",
        "**Dice 单位：%**\n\n",
        "| ID | Acc | Dice (%) | Jaccard |\n",
        "|----|----:|---------:|--------:|\n",
    ]
    for a in order:
        r = _load(a)
        if not r:
            continue
        lines.append(f"| {a} | {r['acc']:.4f} | **{pct(r['dice'])}** | {r['jac']:.4f} |\n")
    out.write_text("".join(lines))
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=("pct10", "pct15", "all"), default="all")
    args = ap.parse_args()
    d = ROOT / "experiments" / "table4_pct"
    d.mkdir(parents=True, exist_ok=True)
    if args.which in ("pct10", "all"):
        write_pct10(d / "PCT10_IMPROVEMENTS.md")
    if args.which in ("pct15", "all"):
        write_pct15(d / "PCT15_LOC_STAGE4.md")


if __name__ == "__main__":
    main()
