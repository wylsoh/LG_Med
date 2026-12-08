#!/usr/bin/env python3
"""Aggregate experiments/exp1_results/*.json → markdown tables."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "exp1_results"
OUT = ROOT / "experiments" / "EXP1_TEXT_EXT.md"


def fmt(x, nd=4):
    if x is None:
        return "—"
    return f"{x:.{nd}f}"


def main() -> int:
    tags = [
        ("exp1a_loc", "Exp1a location-only"),
        ("exp1b_loc_disease", "Exp1b loc+disease"),
        ("exp1c_loc_opacity", "Exp1c loc+opacity"),
        ("exp1d_fullmix", "Exp1d full+neg15%"),
    ]
    rows = []
    for tag, name in tags:
        p = RES / f"{tag}.json"
        if not p.exists():
            rows.append((tag, name, None))
            continue
        rows.append((tag, name, json.loads(p.read_text())))

    lines = [
        "# Exp1 · 文本体系扩展（位置 / 病种 / 棉絮 opacity / 负样本）",
        "",
        "## 路径",
        "",
        "| 项 | 路径 |",
        "|----|------|",
        "| 多族 CSV | `data/qata_prompt_exp1_families/{train,test}.csv` |",
        "| 生成脚本 | `scripts/generate_exp1_prompt_families.py` |",
        "| 配置 | `config/training_exp1{a_loc,b_loc_disease,c_loc_opacity,d_fullmix}.yaml` |",
        "| 分组评估 | `scripts/eval_exp1_families.py` |",
        "| 一键复现 | `bash scripts/run_exp1_suite.sh` |",
        "| 结果 JSON | `experiments/exp1_results/*.json` |",
        "",
        "## 设计要点",
        "",
        "- **不改网络**；CXR-BERT `max_length=24`（GuideDecoder `Conv1d` 固定）。",
        "- 保留原 `Description` 为 location 族；新增 disease / opacity / reason 列。",
        "- dataloader：`prompt_families` 均匀采样；`neg_sample_ratio` 仅 train。",
        "- 官方 test **不混**合成负样本；NegEval 单独报告。",
        "",
        "## 总体结果（官方 test · location 主指标）",
        "",
        "| Exp | Acc | Dice | Jaccard | HD95 | NegEval empty_acc |",
        "|-----|----:|-----:|--------:|-----:|------------------:|",
    ]

    best_tag, best_dice = None, -1.0
    for tag, name, data in rows:
        if data is None:
            lines.append(f"| {name} | — | — | — | — | — |")
            continue
        loc = (data.get("by_family") or {}).get("location") or {}
        neg = (data.get("neg_eval") or {}).get("empty_mask_acc")
        dice = loc.get("dice")
        if dice is not None and dice > best_dice:
            best_dice, best_tag = dice, tag
        lines.append(
            f"| {name} | {fmt(loc.get('acc'))} | {fmt(loc.get('dice'))} | "
            f"{fmt(loc.get('jaccard'))} | {fmt(loc.get('hd95'), 2)} | {fmt(neg)} |"
        )

    lines += [
        "",
        "## 按 prompt 类型分组（Dice）",
        "",
        "| Exp | location | disease | opacity | reason |",
        "|-----|---------:|--------:|--------:|-------:|",
    ]
    for tag, name, data in rows:
        if data is None:
            lines.append(f"| {name} | — | — | — | — |")
            continue
        bf = data.get("by_family") or {}
        lines.append(
            "| {name} | {l} | {d} | {o} | {r} |".format(
                name=name,
                l=fmt((bf.get("location") or {}).get("dice")),
                d=fmt((bf.get("disease") or {}).get("dice")),
                o=fmt((bf.get("opacity") or {}).get("dice")),
                r=fmt((bf.get("reason") or {}).get("dice")),
            )
        )

    lines += [
        "",
        f"## 最佳配置",
        "",
        f"- 以 **官方 test · location Dice** 为准：`{best_tag or 'pending'}`"
        + (f" (Dice={best_dice:.4f})" if best_tag else ""),
        "",
        "## 复现命令",
        "",
        "```bash",
        "cd /root/LG_Med",
        "bash scripts/run_exp1_suite.sh",
        "# 或单组：",
        "python train.py --config ./config/training_exp1b_loc_disease.yaml --no_log_val_images",
        "python scripts/eval_exp1_families.py --config ./config/training_exp1b_loc_disease.yaml \\",
        "  --ckpt save_model/exp1b_loc_disease_best.ckpt \\",
        "  --out_json experiments/exp1_results/exp1b_loc_disease.json",
        "```",
        "",
    ]
    OUT.write_text("\n".join(lines))
    print(f"Wrote {OUT}")
    print(f"best_tag={best_tag} dice={best_dice}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
