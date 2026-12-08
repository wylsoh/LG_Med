#!/usr/bin/env python3
"""Summarize Exp4 decoder ablation on QaTa test."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "exp4_results"
OUT = RES / "SUMMARY.md"
DOC = ROOT / "experiments" / "EXP4_DECODER.md"

TAGS = [
    "exp4_d1",
    "exp4_d2",
    "exp4_d3",
    "exp4_d3_skipfuse",
    "exp4_d3_skipfuse_bias",
]

LABEL = {
    "exp4_d1": "D1 (1×Guide)",
    "exp4_d2": "D2 (2×Guide)",
    "exp4_d3": "D3 (3×Guide)",
    "exp4_d3_skipfuse": "D3+skipfuse",
    "exp4_d3_skipfuse_bias": "D3+skipfuse+bias",
}


def fmt(x, nd=4):
    if x is None:
        return "—"
    return f"{float(x):.{nd}f}"


def main() -> int:
    RES.mkdir(parents=True, exist_ok=True)
    params = {}
    pp = RES / "params.json"
    if pp.exists():
        params = json.loads(pp.read_text())

    rows = []
    for t in TAGS:
        p = RES / f"{t}.json"
        rows.append((t, json.loads(p.read_text()) if p.exists() else None))

    base = None
    for t, d in rows:
        if t == "exp4_d3" and d:
            base = (d.get("test_metrics") or {}).get("dice")

    lines = [
        "# Exp4 · GuideDecoder 空间细节（QaTa test）",
        "",
        "| 变体 | #Guide | skip_fuse | bias | Params | Acc | Dice | Jaccard | HD95 | ΔDice vs D3 |",
        "|------|-------:|-----------|:----:|-------:|----:|-----:|--------:|-----:|------------:|",
    ]
    best_tag, best_dice = None, -1.0
    for t, d in rows:
        meta = params.get(t) or {}
        n = meta.get("n_guide_decoders")
        fuse = meta.get("skip_fuse", "—")
        bias = meta.get("disease_bias")
        nparam = meta.get("total")
        if d:
            n = d.get("n_guide_decoders", n)
            fuse = d.get("skip_fuse", fuse)
            bias = d.get("disease_bias", bias)
            nparam = d.get("params") or nparam
        if not d:
            lines.append(
                f"| {LABEL[t]} | {n if n is not None else '—'} | {fuse} | "
                f"{'Y' if bias else ('N' if bias is False else '—')} | "
                f"{nparam if nparam else '—'} | — | — | — | — | — |"
            )
            continue
        m = d.get("test_metrics") or {}
        dice = m.get("dice")
        if dice is not None and float(dice) > best_dice:
            best_dice, best_tag = float(dice), t
        delta = None if (dice is None or base is None) else float(dice) - float(base)
        lines.append(
            f"| {LABEL[t]} | {n} | {fuse} | {'Y' if bias else 'N'} | "
            f"{nparam if nparam else '—'} | "
            f"{fmt(m.get('acc'))} | {fmt(m.get('dice'))} | {fmt(m.get('jaccard'))} | "
            f"{fmt(m.get('hd95'), 2)} | "
            f"{'—' if delta is None else f'{delta:+.4f}'} |"
        )

    lines += [
        "",
        f"**最佳配置（QaTa Dice）**: `{best_tag or 'pending'}`"
        + (f" (Dice={best_dice:.4f})" if best_tag else ""),
        "",
        "固定：Exp1a location + Exp2-A1 ImageNet；无自然图混合（Exp3 未定时默认 mix00）。",
        "结构：`n_guide_decoders` 控制文本引导层数；`skip_fuse=deep` 为高分辨率 skip 的 2×3×3 conv residual fuse；"
        "`disease_bias` 对 pneumonia/opacity token 加轻量可学习偏置（不改 forward 接口）。",
        "",
        "```bash",
        "bash scripts/run_exp4_parallel.sh",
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
