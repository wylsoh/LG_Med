# Exp2 · Vision 初始化对照（rad-dit 理念）

## 固定因素（相对 Exp1 最佳文本）

| 项 | 取值 |
|----|------|
| 文本 | **Exp1a location-only**（`prompt_families=location`，官方 Description） |
| 文本侧 | CXR-BERT `./lib/BiomedVLP-CXR-BERT-specialized`（冻结） |
| Decoder | 论文 3×GuideDecoder（不改结构） |
| 超参 | bs32 · lr 3e-4 · max 100 · patience 20 · `subset_seed=42` |
| 数据 | QaTa 官方划分；CSV `data/qata_prompt_exp1_families/` |

**只改** Vision encoder 初始化（`MODEL.vision_init`）。

## 组别

| ID | 初始化 | Config | 状态 |
|----|--------|--------|------|
| **A0** | ConvNeXt **random** (`from_config`) | `config/training_exp2_a0_random.yaml` | 排队 |
| **A1** | ConvNeXt **ImageNet**（论文默认） | `config/training_exp2_a1_imagenet.yaml` | = Exp1a 协议复用 |
| **A2** | 医学域视觉预训练 | — | **跳过**（见下） |
| **A3** | IN 加载后 **统计匹配重初始化** | `config/training_exp2_a3_stat_shuffle.yaml` | 排队 |

### A2 跳过原因

- 本仓库骨架绑定 **ConvNeXt-Tiny** + HF `AutoModel`（`lib/convnext-tiny-224`）。
- **RadImageNet** 官方预训练仅为 ResNet50 / DenseNet121 / InceptionV3 / InceptionResNetV2，**无 ConvNeXt-Tiny**。
- 公开 CXR ConvNeXt（如 CheXpert fine-tune）多为 **ConvNeXt-Base/Large**、分辨率与头结构不兼容，无法在「不改网络」约束下 drop-in。
- 因此 A2 不训练；结论中注明医学预训练对照缺失。

### A3 操作定义

加载 ImageNet 权重后，对每个 float 参数张量：采样与该张量同形状的高斯噪声，再仿射到原张量的 **μ / σ**（结构被破坏，一/二阶统计保留）。`vision_init_seed=42`。

## 复现

```bash
cd /root/LG_Med
# A1：协议同 Exp1a，可直接复用其 ckpt / metrics
bash scripts/run_exp2_parallel.sh   # A0 + A3 并行；A1 从 Exp1a 对齐

python scripts/eval_exp1_families.py \
  --config ./config/training_exp2_a0_random.yaml \
  --ckpt save_model/exp2_a0_random_best.ckpt \
  --families location --neg_eval_n 0 \
  --out_json experiments/exp2_results/exp2_a0_random.json
```

## 结果表（相对 A1 的 Δ）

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
