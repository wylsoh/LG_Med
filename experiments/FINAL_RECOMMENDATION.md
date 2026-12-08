# Exp1–Exp5 汇总与最终推荐

## 已完成结论（截至当前跑通结果）

| Exp | 问题 | 结论 | 最佳点 |
|-----|------|------|--------|
| **1** 文本族 | location / +disease / +opacity / fullmix | location-only 医学 Dice 最高 | **Exp1a location** Dice **0.9083** |
| **2** 视觉初始化 | random / ImageNet / medical / stat-shuffle | ImageNet 为默认且最佳；medical 跳过 | **A1 ImageNet**（=Exp1a） |
| **3** 自然 referring 混合 | 0/5/15/25% | 数据与管线就绪（synth fallback）；扫参排队中 | 暂用 **0%**；关注 15% |
| **4** Decoder | 1/2/3 Guide + skipfuse | 代码/消融就绪；D3 复用基线 | 暂用 **3×GuideDecoder** |
| **5** 文本压力 | pneumonia/opacity/airspace/neg | 有文本敏感但 **负样本失效**；pneu≈airspace | 见下 |

## 文本可控性（Exp5）

| 指标 | Baseline Exp1a |
|------|----------------|
| location Dice（子集） | 0.846 |
| pneumonia Dice | 0.776 |
| fluffy opacity Dice | 0.765 |
| airspace Dice | 0.776 |
| cross-prompt mask IoU | 0.814 |
| pneumonia↔airspace IoU | **0.972** |
| Neg empty-acc | **0.000** |
| 高一致失败率 | 33% |

**结论**：模型对正样本 paraphrases 有弱–中等响应，但**几乎不听负样本**；pneumonia 与 airspace opacity 输出几乎相同。  
已实现最小修复：`neg_sample_ratio=0.25` + 多 family 混合 + `text_contrast_weight=0.5` 短训（`training_exp5_textfix.yaml`，排队执行）。

失败可视化：`experiments/figures/exp5/`.

## 最终推荐配置（部署默认）

```yaml
# 医学分割主配置
vision_init: imagenet
n_guide_decoders: 3
skip_fuse: none          # Exp4 扫完若 skipfuse 更优再替换
prompt_families: location
neg_sample_ratio: 0.25   # Exp5：强烈建议打开
text_contrast_weight: 0.5  # 或仅用 neg_sample；二者可叠加
refer_mix_ratio: 0.0     # Exp3 锁定 15% 前保持 0
```

**Checkpoint**：`save_model/exp1a_loc_best.ckpt`（textfix 完成后优先 `exp5_textfix_best.ckpt`，若 location Dice 不掉点且 Neg empty-acc↑）。

## 一键复现

```bash
cd /root/LG_Med
bash scripts/reproduce_exp1_to_exp5.sh
# 或分阶段：
# bash scripts/run_exp1_parallel.sh
# bash scripts/run_exp2_parallel.sh
# bash scripts/run_exp3_parallel.sh
# bash scripts/run_exp4_parallel.sh
# bash scripts/run_exp5_textfix.sh
```

## 仍在 GPU 队列

Exp2-A0/A3 → Exp3 mix 5/15/25 → Exp4 D1/D2/skipfuse → Exp5 textfix。  
完成后用各 `experiments/exp*_results/SUMMARY.md` 更新本表中的暂定项。

完整报告见 [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md)。
