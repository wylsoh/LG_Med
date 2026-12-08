# Exp4 · GuideDecoder 空间细节（QaTa test）

| 变体 | #Guide | skip_fuse | bias | Params | Acc | Dice | Jaccard | HD95 | ΔDice vs D3 |
|------|-------:|-----------|:----:|-------:|----:|-----:|--------:|-----:|------------:|
| D1 (1×Guide) | 1 | none | N | 146777429 | 0.9779 | 0.9078 | 0.8311 | 17.79 | -0.0006 |
| D2 (2×Guide) | 2 | none | N | 148258818 | 0.9786 | 0.9110 | 0.8365 | 15.73 | +0.0026 |
| D3 (3×Guide) | 3 | none | N | 153580891 | 0.9779 | 0.9083 | 0.8320 | 18.22 | +0.0000 |
| D3+skipfuse | 3 | deep | N | 158809051 | 0.9787 | 0.9110 | 0.8366 | 16.10 | +0.0027 |
| D3+skipfuse+bias | 3 | deep | Y | 158810587 | 0.9784 | 0.9097 | 0.8344 | 16.33 | +0.0014 |

**最佳配置（QaTa Dice）**: `exp4_d3_skipfuse` (Dice=0.9110)

固定：Exp1a location + Exp2-A1 ImageNet；无自然图混合（Exp3 未定时默认 mix00）。
结构：`n_guide_decoders` 控制文本引导层数；`skip_fuse=deep` 为高分辨率 skip 的 2×3×3 conv residual fuse；`disease_bias` 对 pneumonia/opacity token 加轻量可学习偏置（不改 forward 接口）。

```bash
bash scripts/run_exp4_parallel.sh
```
