#!/usr/bin/env python3
"""Build Exp2 comparison table with Δ vs A1."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "exp2_results"
OUT_MD = ROOT / "experiments" / "exp2_results" / "SUMMARY.md"
OUT_EXP = ROOT / "experiments" / "EXP2_VISION_INIT.md"


def fmt(x, nd=4):
    if x is None:
        return "—"
    return f"{float(x):.{nd}f}"


def main() -> int:
    RES.mkdir(parents=True, exist_ok=True)
    order = [
        ("exp2_a0_random", "A0 random"),
        ("exp2_a1_imagenet", "A1 ImageNet"),
        ("exp2_a2_medical_SKIPPED", "A2 medical"),
        ("exp2_a3_stat_shuffle", "A3 IN→stat-reinit"),
    ]
    rows = {}
    for tag, _ in order:
        p = RES / f"{tag}.json"
        if p.exists():
            rows[tag] = json.loads(p.read_text())

    a1 = (rows.get("exp2_a1_imagenet") or {}).get("test_metrics") or {}
    a1_dice = a1.get("dice")

    lines = [
        "# Exp2 · Vision init 对照表",
        "",
        "固定：Exp1a location 文本 · CXR-BERT · 3×GuideDecoder · bs32 / seed42。",
        "",
        "| ID | Vision init | Acc | Dice | Jaccard | HD95 | ΔDice vs A1 |",
        "|----|-------------|----:|-----:|--------:|-----:|------------:|",
    ]
    conclusion = []
    for tag, name in order:
        data = rows.get(tag)
        if not data:
            lines.append(f"| {name} | — | — | — | — | — | — |")
            continue
        if data.get("status") == "skipped":
            lines.append(
                f"| {name} | skipped | — | — | — | — | — |"
            )
            continue
        m = data.get("test_metrics") or {}
        dice = m.get("dice")
        delta = None if (dice is None or a1_dice is None) else float(dice) - float(a1_dice)
        dlt = "—" if delta is None else f"{delta:+.4f}"
        lines.append(
            f"| {name} | {data.get('vision_init')} | {fmt(m.get('acc'))} | "
            f"{fmt(m.get('dice'))} | {fmt(m.get('jaccard'))} | {fmt(m.get('hd95'), 2)} | {dlt} |"
        )

    # conclusion helpers
    a0 = (rows.get("exp2_a0_random") or {}).get("test_metrics") or {}
    a3 = (rows.get("exp2_a3_stat_shuffle") or {}).get("test_metrics") or {}
    if a1_dice is not None and a0.get("dice") is not None:
        if float(a1_dice) > float(a0["dice"]) + 0.005:
            conclusion.append(
                f"A1 ImageNet Dice {a1_dice:.4f} > A0 random {a0['dice']:.4f} "
                f"(Δ={float(a1_dice)-float(a0['dice']):+.4f}) → **支持自然图初始化优于从零**。"
            )
        else:
            conclusion.append(
                "A1 未明显优于 A0 → **不支持**「自然图初始化显著优于从零」于本设定。"
            )
    if a1_dice is not None and a3.get("dice") is not None:
        if abs(float(a1_dice) - float(a3["dice"])) < 0.005:
            conclusion.append(
                "A3≈A1 → ImageNet 收益可能主要来自统计量而非空间结构。"
            )
        elif float(a1_dice) > float(a3["dice"]) + 0.005:
            conclusion.append(
                f"A1 > A3 (Δ={float(a1_dice)-float(a3['dice']):+.4f}) → "
                "**结构化预训练特征有用**，不只是 μ/σ。"
            )
        else:
            conclusion.append("A3 ≥ A1 → 统计匹配重初始化未损害（或更好），需谨慎解读。")
    conclusion.append(
        "A2 跳过：无 ConvNeXt-Tiny 医学域 drop-in 权重（RadImageNet 无此骨干）。"
    )

    lines += ["", "## 结论", ""]
    lines += [f"- {c}" for c in conclusion]
    lines += [
        "",
        "## 复现",
        "",
        "```bash",
        "bash scripts/run_exp2_parallel.sh",
        "```",
        "",
    ]
    text = "\n".join(lines)
    OUT_MD.write_text(text)
    # append/replace results section in EXP2 doc
    doc = OUT_EXP.read_text() if OUT_EXP.exists() else ""
    marker = "## 结果表（相对 A1 的 Δ）"
    if marker in doc:
        doc = doc.split(marker)[0] + text.replace("# Exp2 · Vision init 对照表", marker)
    else:
        doc = doc.rstrip() + "\n\n" + text
    OUT_EXP.write_text(doc)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
