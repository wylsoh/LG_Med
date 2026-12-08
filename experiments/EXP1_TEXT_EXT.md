# Exp1 · 文本体系扩展（位置 / 病种 / 棉絮 opacity / 负样本）

## 路径

| 项 | 路径 |
|----|------|
| 多族 CSV | `data/qata_prompt_exp1_families/{train,test}.csv` |
| 生成脚本 | `scripts/generate_exp1_prompt_families.py` |
| 配置 | `config/training_exp1{a_loc,b_loc_disease,c_loc_opacity,d_fullmix}.yaml` |
| 分组评估 | `scripts/eval_exp1_families.py` |
| **并行复现** | `bash scripts/run_exp1_parallel.sh`（`MAX_PARALLEL=2`） |
| 串行 | `MAX_PARALLEL=1 bash scripts/run_exp1_parallel.sh` |
| 结果 JSON | `experiments/exp1_results/*.json` |

## 当前进度（并行）

- **Exp1a done** — location Dice **0.9083** / Acc 0.9779 / Jac 0.8320 / HD95 18.22（NegEval empty_acc=0，无负样本训练）
- **Exp1b + Exp1c** 双卡位并行训练中（~17GB VRAM）
- **Exp1d** 由 `watch_exp1_parallel.sh` 在显存空出后自动启动并评估

## 设计要点

- **不改网络**；CXR-BERT `max_length=24`（GuideDecoder `Conv1d` 固定）。
- 保留原 `Description` 为 location 族；新增 disease / opacity / reason 列。
- dataloader：`prompt_families` 均匀采样；`neg_sample_ratio` 仅 train。
- 官方 test **不混**合成负样本；NegEval 单独报告。

## 总体结果（官方 test · location 主指标）

| Exp | Acc | Dice | Jaccard | HD95 | NegEval empty_acc |
|-----|----:|-----:|--------:|-----:|------------------:|
| Exp1a location-only | 0.9779 | **0.9083** | 0.8320 | 18.22 | 0.00 |
| Exp1b loc+disease | — | — | — | — | training |
| Exp1c loc+opacity | — | — | — | — | training |
| Exp1d full+neg15% | — | — | — | — | queued |

## 按 prompt 类型分组（Dice）

| Exp | location | disease | opacity | reason |
|-----|---------:|--------:|--------:|-------:|
| Exp1a location-only | **0.9083** | 0.8390 | 0.8148 | 0.7668 |
| Exp1b loc+disease | — | — | — | — |
| Exp1c loc+opacity | — | — | — | — |
| Exp1d full+neg15% | — | — | — | — |

## 最佳配置

- 暂仅 Exp1a 完成；以 **官方 test · location Dice** 为准，当前领先：`exp1a_loc` (0.9083)

## 复现命令

```bash
cd /root/LG_Med
bash scripts/run_exp1_suite.sh
# 或单组：
python train.py --config ./config/training_exp1b_loc_disease.yaml --no_log_val_images
python scripts/eval_exp1_families.py --config ./config/training_exp1b_loc_disease.yaml \
  --ckpt save_model/exp1b_loc_disease_best.ckpt \
  --out_json experiments/exp1_results/exp1b_loc_disease.json
```
