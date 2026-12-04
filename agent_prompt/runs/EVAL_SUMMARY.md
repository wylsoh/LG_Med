# Agent 提示词评估结果（仓库内直接跑）

数据：LViT 发布的 QaTa-COV19 / MosMedData+ 文本标注（已转 `data/qata_prompt/*.csv`）。

命令：

```bash
python3 eval_agent_metrics.py --csv data/qata_prompt/test.csv --out agent_prompt/runs/eval_qata_test.json
python3 eval_agent_metrics.py --csv data/qata_prompt/mosmed_test.csv --out agent_prompt/runs/eval_mosmed_test.json
```

## 1) 生成描述准确性（相对 GT Description）

### QaTa test（n=2113）

| condition | exact | nature | quantity | loc Jaccard | slot macro |
|-----------|------:|-------:|---------:|------------:|-----------:|
| bad_init | 0.003 | 0.207 | 0.198 | 0.074 | 0.136 |
| noisy_draft | 0.103 | 0.805 | 0.653 | 0.722 | 0.626 |
| **refined** | **0.319** | **0.973** | 0.504 | **0.998** | **0.825** |
| oracle_draft | 0.325 | 1.000 | 1.000 | 0.998 | 0.999 |

解读：
- 反馈修正显著提升 **方位 / laterality**（locJac 0.72→1.00，nature 0.81→0.97）。
- **quantity 反而下降**：数据集常写 “two infected areas” 同时又写 “all left/right lung”（可展开为 6 区）。refine 按区域数改写数量，更贴几何、但不贴原文数字措辞。
- exact match 仍不高：措辞（all left lung vs 枚举三区）差异大，看 slot/loc 更合理。

### MosMed test（n=273）

| condition | exact | nature | quantity | loc Jaccard | slot macro |
|-----------|------:|-------:|---------:|------------:|-----------:|
| noisy_draft | 0.147 | 0.850 | 0.626 | 0.750 | 0.654 |
| refined | 0.154 | 1.000 | 0.341 | 1.000 | 0.780 |
| oracle_draft | 0.718 | 1.000 | 1.000 | 1.000 | 1.000 |

## 2) 这种方式对分割有没有帮助？（代理实验）

当前云端环境 **无 LanGuide 权重/影像**，因此用 **text→mask painter** 作代理：假设分割器服从提示中的肺区，则提示越好，Dice 应越高。

### QaTa test

| condition | Dice | IoU |
|-----------|-----:|----:|
| empty_generic | 0.226 | 0.159 |
| bad_init | 0.120 | 0.074 |
| agent_draft | 0.815 | 0.724 |
| **agent_refined** | **1.000** | **1.000** |
| gt_oracle | 1.000 | 1.000 |

结论（代理意义下）：
- **有帮助**：draft 已远好于错误/空泛提示；refine 进一步把方位对齐到 GT，代理 Dice 拉满。
- 这 **不等于** 真实 LanGuide Dice；只说明「更准的方位提示」对文本条件分割是有因果增益的。

## 3) 真实 LanGuide 分割（AutoDL，已跑）

QaTa test（n=2113，`medseg.ckpt`）：

| condition | Dice | IoU |
|-----------|-----:|----:|
| empty_generic | 0.497 | 0.361 |
| bad_init | 0.437 | 0.303 |
| agent_draft | 0.667 | 0.537 |
| **agent_refined** | **0.719** | **0.607** |
| gt_text | 0.839 | 0.753 |

结论：agent 提示相对 empty/bad **有真实增益**；refine 再 +~0.05，但仍低于 gt_text ~0.12。详见 `CONTINUE.md` §5。

## 4) Mask 接地提示变体（推理换文，未重训）

`eval_prompt_variants.py` 全量 QaTa test（n=2113，`base_best.ckpt`，2026-12-03）：

| condition | Dice | IoU |
|-----------|-----:|----:|
| gt_original | 0.841 | 0.756 |
| mask_classic | 0.829 | 0.737 |
| mask_rich | 0.813 | 0.717 |
| mask_sized | 0.802 | 0.707 |

旧权重偏好原标注；sized 掉点最大（OOD）。  
**配对重训已完成**：sized Dice **0.9081**（`1203_2017_sized_bs32`）· sized_ext **0.9090**（`1203_2230_sized_ext_bs32`）；均未超 rich_pct100 0.9122。  
产物：`eval_prompt_variants_sized_test.json` / `*_smoke.json` · 总表见 `experiments/RESULTS_TABLE.md` §9。

## 文件

- `EVAL_SUMMARY.md`：本摘要  
- `../CONTINUE.md`：实验记忆 / 接着跑  
- `eval_qata_test.json` / `eval_mosmed_test.json`：代理评估  
- `eval_langguide_smoke.json` / `eval_langguide_test.json`：真实 LanGuide Dice  
- `eval_prompt_variants_test.json`：mask classic/rich 全量推理对比  
- `eval_prompt_variants_smoke.json`：同上 smoke  
- `eval_*.log`：终端表  



