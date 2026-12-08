#!/usr/bin/env python3
"""Write Exp5 SUMMARY + update EXP5 doc from controllability JSONs."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "exp5_results"
OUT = RES / "SUMMARY.md"
DOC = ROOT / "experiments" / "EXP5_TEXT_STRESS.md"


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def fmt(x, nd=4):
    if x is None:
        return "—"
    return f"{float(x):.{nd}f}"


def table_block(title: str, d) -> list:
    lines = [f"### {title}", ""]
    if not d:
        lines += ["*(pending)*", ""]
        return lines
    dice = d.get("dice_by_prompt") or {}
    lines += [
        "| Prompt | Dice |",
        "|--------|-----:|",
    ]
    for k in ("location", "disease", "opacity", "airspace", "reason", "neg0", "neg1"):
        m = (dice.get(k) or {}).get("mean")
        lines.append(f"| {k} | {fmt(m)} |")
    po = d.get("pneumonia_vs_opacity") or {}
    neg = d.get("neg_eval") or {}
    lines += [
        "",
        f"- cross-prompt mask IoU mean: **{fmt(d.get('cross_prompt_iou_mean'))}**",
        f"- pneumonia↔fluffy mask IoU: {fmt(po.get('mask_iou_pneu_fluffy_mean'))}",
        f"- pneumonia↔airspace mask IoU: {fmt(po.get('mask_iou_pneu_airspace_mean'))}",
        f"- Dice bias (pneu−fluffy): {fmt(po.get('dice_bias_pneu_minus_fluffy'))}",
        f"- Neg empty-acc (neg0/neg1): {fmt(neg.get('empty_acc_neg0'))} / {fmt(neg.get('empty_acc_neg1'))}",
        f"- failure_rate (prompt-IoU≥thresh): {fmt(d.get('failure_rate'))}",
        f"- conclusion: {d.get('conclusion')}",
        "",
    ]
    return lines


def main() -> int:
    RES.mkdir(parents=True, exist_ok=True)
    base = load("controllability.json")
    fix = load("controllability_textfix.json")
    fam = load("textfix_families.json")

    lines = [
        "# Exp5 · opacity/pneumonia 文本压力与可控性",
        "",
        "固定模型：Exp1a / Exp2-A1（当前最佳 Dice=0.9083）。",
        "",
    ]
    lines += table_block("Baseline（Exp1a，无负样本训练）", base)
    lines += table_block("After textfix（neg+contrast 短训）", fix)
    if fam:
        loc = (fam.get("by_family") or {}).get("location") or {}
        neg = fam.get("neg_eval") or {}
        lines += [
            "### textfix official location metrics",
            "",
            f"- Dice={fmt(loc.get('dice'))} Jaccard={fmt(loc.get('jaccard'))} HD95={fmt(loc.get('hd95'),2)}",
            f"- NegEval empty_acc={fmt(neg.get('empty_mask_acc'))}",
            "",
        ]
    lines += [
        "失败样例图：`experiments/figures/exp5/`（及 `exp5_textfix/`）。",
        "",
        "```bash",
        "python scripts/build_exp5_prompt_csv.py",
        "python scripts/eval_exp5_controllability.py",
        "bash scripts/run_exp5_textfix.sh   # if negatives ignored",
        "```",
        "",
    ]
    text = "\n".join(lines)
    OUT.write_text(text)
    if DOC.exists():
        doc = DOC.read_text()
        marker = "## 结果表"
        if marker in doc:
            doc = doc.split(marker)[0] + marker + "\n\n" + text
        else:
            doc = doc.rstrip() + "\n\n" + text
        DOC.write_text(doc)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
