# Exp2 · Vision init 对照表

固定：Exp1a location 文本 · CXR-BERT · 3×GuideDecoder · bs32 / seed42。

| ID | Vision init | Acc | Dice | Jaccard | HD95 | ΔDice vs A1 |
|----|-------------|----:|-----:|--------:|-----:|------------:|
| A0 random | random | 0.9740 | 0.8928 | 0.8063 | 18.85 | -0.0155 |
| A1 ImageNet | imagenet | 0.9779 | 0.9083 | 0.8320 | 18.22 | +0.0000 |
| A2 medical | skipped | — | — | — | — | — |
| A3 IN→stat-reinit | None | 0.9726 | 0.8873 | 0.7974 | 21.24 | -0.0210 |

## 结论

- A1 ImageNet Dice 0.9083 > A0 random 0.8928 (Δ=+0.0155) → **支持自然图初始化优于从零**。
- A1 > A3 (Δ=+0.0210) → **结构化预训练特征有用**，不只是 μ/σ。
- A2 跳过：无 ConvNeXt-Tiny 医学域 drop-in 权重（RadImageNet 无此骨干）。

## 复现

```bash
bash scripts/run_exp2_parallel.sh
```
