#!/usr/bin/env python3
"""Summarize Exp3 mix-ratio sweep on QaTa test."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "exp3_results"
OUT = RES / "SUMMARY.md"
DOC = ROOT / "experiments" / "EXP3_REFER_MIX.md"


def fmt(x, nd=4):
    if x is None:
        return "—"
    return f"{float(x):.{nd}f}"


def main() -> int:
    RES.mkdir(parents=True, exist_ok=True)
    tags = ["exp3_mix00", "exp3_mix05", "exp3_mix15", "exp3_mix25"]
    rows = []
    for t in tags:
        p = RES / f"{t}.json"
        rows.append((t, json.loads(p.read_text()) if p.exists() else None))

    base = None
    for t, d in rows:
        if t == "exp3_mix00" and d:
            base = (d.get("test_metrics") or {}).get("dice")

    lines = [
        "# Exp3 · referring 混合比例扫（QaTa test only）",
        "",
        "| Mix | Acc | Dice | Jaccard | HD95 | ΔDice vs 0% |",
        "|----:|----:|-----:|--------:|-----:|------------:|",
    ]
    best_tag, best_dice = None, -1.0
    for t, d in rows:
        pct = int(t.replace("exp3_mix", ""))
        if not d:
            lines.append(f"| {pct}% | — | — | — | — | — |")
            continue
        m = d.get("test_metrics") or {}
        dice = m.get("dice")
        if dice is not None and float(dice) > best_dice:
            best_dice, best_tag = float(dice), t
        delta = None if (dice is None or base is None) else float(dice) - float(base)
        lines.append(
            f"| {pct}% | {fmt(m.get('acc'))} | {fmt(m.get('dice'))} | "
            f"{fmt(m.get('jaccard'))} | {fmt(m.get('hd95'), 2)} | "
            f"{'—' if delta is None else f'{delta:+.4f}'} |"
        )

    lines += [
        "",
        f"**最佳比例（QaTa Dice）**: `{best_tag or 'pending'}`"
        + (f" (Dice={best_dice:.4f})" if best_tag else ""),
        "",
        "数据：合成 referring 最小包（RefCOCO 不可达时的 fallback）；评估不含自然测试集。",
        "",
        "```bash",
        "bash scripts/run_exp3_parallel.sh",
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
