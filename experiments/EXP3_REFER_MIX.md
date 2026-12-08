# Exp3 · 自然图 referring 混合训练

## 固定因素

| 项 | 取值 |
|----|------|
| 文本 | Exp1a **location-only** |
| Vision init | Exp2 **A1 ImageNet**（当前最佳/论文默认） |
| Decoder / 超参 | 3×GuideDecoder · bs32 · lr3e-4 · seed42 |

## 数据

| 路径 | 说明 |
|------|------|
| `data/refer_mix/manifest.jsonl` | 混合索引（→ `/root/autodl-tmp/refer_data/mix_pack/`） |
| `scripts/prepare_refer_mix.py` | 准备脚本 |

**本机现状（已切换）**：用你上传的 RefCOCO 标注 + AutoDL 公共盘 `/autodl-pub/data/COCO14/train2014.zip`，已建成 **8000** 条 UNC train 子集（`source=refcoco_unc`），manifest：`data/refer_mix/manifest.jsonl` → `mix_pack_refcoco/`。

```bash
# 重建（本地，无需外网）
python scripts/prepare_refer_mix.py --from-refcoco --n 8000
```

医学测试 **仅用 QaTa test**，自然数据不参与医学指标。

## 混合比例

| Config | `refer_mix_ratio` | 含义 |
|--------|------------------:|------|
| `config/training_exp3_mix00.yaml` | 0.00 | 纯医学（=A1/Exp1a 对照） |
| `config/training_exp3_mix05.yaml` | 0.05 | 约 5% batch 为自然 referring |
| `config/training_exp3_mix15.yaml` | 0.15 | **对齐 rad-dit ~15%** |
| `config/training_exp3_mix25.yaml` | 0.25 | 25% |

实现：`utils/dataset_mix.py` · `MixedReferQaTa`（epoch 长度=医学 train；按概率抽自然样本）。Loss：共用 Dice+CE；`natural_loss_weight=1.0`。

## 复现

```bash
cd /root/LG_Med
python scripts/prepare_refer_mix.py --force-synth --n 2000
bash scripts/run_exp3_parallel.sh
```

## 结果表

# Exp3 · referring 混合比例扫（QaTa test only）

| Mix | Acc | Dice | Jaccard | HD95 | ΔDice vs 0% |
|----:|----:|-----:|--------:|-----:|------------:|
| 0% | 0.9779 | 0.9083 | 0.8320 | 18.22 | +0.0000 |
| 5% | 0.9776 | 0.9054 | 0.8271 | 17.20 | -0.0030 |
| 15% | 0.9768 | 0.9051 | 0.8267 | 17.70 | -0.0032 |
| 25% | 0.9773 | 0.9068 | 0.8294 | 16.49 | -0.0016 |

**最佳比例（QaTa Dice）**: `exp3_mix00` (Dice=0.9083)

数据：合成 referring 最小包（RefCOCO 不可达时的 fallback）；评估不含自然测试集。

```bash
bash scripts/run_exp3_parallel.sh
```
