# Exp4 · GuideDecoder 空间细节增强

## 固定因素

| 项 | 取值 |
|----|------|
| 文本 | Exp1a **location-only** |
| Vision init | Exp2 **A1 ImageNet** |
| 自然混合 | **0%**（Exp3 结果未锁定前默认 mix00；若 Exp3 选出更优比例再复跑） |
| 超参 | bs32 · lr3e-4 · seed42 · patience20 |

## 结构改动（模块化）

### 1. 层数消融 `n_guide_decoders ∈ {1,2,3}`（对齐论文 Table 2）

- 始终保留 3 个 `GuideDecoder` 上采样路径（通道对齐）。
- 仅对**最浅的 N 级**启用文本 cross-attn（`use_guide=True`）；更深阶段退化为纯 `UnetrUpBlock`。
- `N=3` = 论文默认；`N=2` 关掉 decoder16 引导；`N=1` 仅 decoder4 引导。

### 2. Skip 增强 `skip_fuse=deep`（选更深 conv fuse，非 boundary head）

在每个**启用引导**的 `GuideDecoder` 中，`UnetrUp` 之后增加：

`cat(up, skip) → Conv3×3-BN-GELU → Conv3×3-BN-GELU`，以 **residual** 加回；末层 Conv 零初始化，训练起步接近恒等，降低不稳定性。

### 3. 可选 `disease_bias`

`DiseasePromptBias`：从 `input_ids` 检测 pneumonia / opacity 子词，对最后一层文本隐状态加可学习 `[2, 768]` 偏置。不改 `forward(data)` 接口。

## 变体

| Tag | Config | 说明 |
|-----|--------|------|
| `exp4_d1` | `training_exp4_d1.yaml` | 1×Guide |
| `exp4_d2` | `training_exp4_d2.yaml` | 2×Guide |
| `exp4_d3` | `training_exp4_d3.yaml` | 3×Guide（=Exp1a/A1，复用指标） |
| `exp4_d3_skipfuse` | `training_exp4_d3_skipfuse.yaml` | D3 + deep skip fuse |
| `exp4_d3_skipfuse_bias` | `training_exp4_d3_skipfuse_bias.yaml` | + disease bias |

## 复现

```bash
cd /root/LG_Med
python scripts/count_exp4_params.py
bash scripts/run_exp4_parallel.sh
```

## 代码 diff 摘要

- `utils/layers.py`：`GuideDecoder` 增加 `use_guide` / `skip_fuse`
- `utils/model.py`：`LanGuideMedSeg` 增加 `n_guide_decoders` / `skip_fuse` / `disease_bias`；新增 `DiseasePromptBias`
- `engine/wrapper.py`：从 config 透传上述字段

## 结果表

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
