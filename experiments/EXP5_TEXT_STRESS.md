# Exp5 · opacity / pneumonia 文本压力测试

## 固定模型

当前最佳：**Exp1a location + ImageNet ConvNeXt**（Dice 0.9083 / HD95 18.22）。  
Exp3/4 扫参未完成前不切换。

## 评测协议

同图多 prompt（`data/qata_prompt_exp5/`）：

| Key | 模板 |
|-----|------|
| location | 原始 Description |
| disease | `Segment pneumonia in {LOC}.` |
| opacity | `Fluffy opacity in {LOC}.` |
| airspace | `Airspace opacity in {LOC}.` |
| reason | `Opacity in {LOC}; pneumonia?` |
| neg* | 教学负样本（无病灶） |

指标：各 prompt Dice；同图 prompt 间 mask IoU；pneumonia vs opacity 偏差；负样本 empty-mask 率。

## 基线发现（400 test 子集）

- 正样本 prompt 间 mean IoU ≈ **0.81** → 有一定文本敏感，但未崩到完全同 mask。
- **pneumonia ↔ airspace IoU ≈ 0.97** → 几乎不区分这两种易混表述。
- **Neg empty-acc = 0** → 负样本完全被忽略（总输出病灶 mask）。
- failure_rate（mean prompt-IoU≥0.92）≈ **33%**。

## 最小修复（已实现）

1. 训练混合 `prompt_families=location,disease,opacity,airspace,reason`
2. `neg_sample_ratio=0.25`（空 GT）
3. `text_contrast_weight=0.5`：同图再前向一条负文本，DiceCE→空 + 与正预测重叠惩罚
4. 从 Exp1a ckpt 短训 ≤20 epoch（`config/training_exp5_textfix.yaml`）

## 结果表

# Exp5 · opacity/pneumonia 文本压力与可控性

固定模型：Exp1a / Exp2-A1（当前最佳 Dice=0.9083）。

### Baseline（Exp1a，无负样本训练）

| Prompt | Dice |
|--------|-----:|
| location | 0.8465 |
| disease | 0.7762 |
| opacity | 0.7647 |
| airspace | 0.7755 |
| reason | 0.7194 |
| neg0 | 0.6918 |
| neg1 | 0.7296 |

- cross-prompt mask IoU mean: **0.8140**
- pneumonia↔fluffy mask IoU: 0.8348
- pneumonia↔airspace mask IoU: 0.9716
- Dice bias (pneu−fluffy): 0.0115
- Neg empty-acc (neg0/neg1): 0.0000 / 0.0000
- failure_rate (prompt-IoU≥thresh): 0.3325
- conclusion: TEXT_SENSITIVE: prompts change predictions (mean pairwise IoU=0.814). Pneu−fluffy Dice bias=+0.0115.

### After textfix（neg+contrast 短训）

| Prompt | Dice |
|--------|-----:|
| location | 0.8342 |
| disease | 0.8374 |
| opacity | 0.8371 |
| airspace | 0.8370 |
| reason | 0.8381 |
| neg0 | 0.0000 |
| neg1 | 0.0000 |

- cross-prompt mask IoU mean: **0.9657**
- pneumonia↔fluffy mask IoU: 0.9696
- pneumonia↔airspace mask IoU: 0.9862
- Dice bias (pneu−fluffy): 0.0003
- Neg empty-acc (neg0/neg1): 1.0000 / 1.0000
- failure_rate (prompt-IoU≥thresh): 0.8850
- conclusion: TEXT_COLLAPSE: masks barely change across location/pneumonia/opacity prompts (mean pairwise IoU=0.966 ≥ 0.92). Recommend contrastive same-image multi-prompt loss + neg sampling.

### textfix official location metrics

- Dice=0.9041 Jaccard=0.8249 HD95=18.00
- NegEval empty_acc=1.0000

失败样例图：`experiments/figures/exp5/`（及 `exp5_textfix/`）。

```bash
python scripts/build_exp5_prompt_csv.py
python scripts/eval_exp5_controllability.py
bash scripts/run_exp5_textfix.sh   # if negatives ignored
```
