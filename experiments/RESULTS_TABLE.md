# 实验结果对比总表


> Exp1–Exp5 汇总报告：[`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md)

> 指标与训练参数对齐原论文 Zhong et al., MICCAI 2023（[arXiv:2307.03942](https://arxiv.org/abs/2307.03942)）  
> **指标**（论文 §3.2 / Table 1）：**Acc / Dice / Jaccard**（本仓库 `evaluate.py` 中 Jaccard ≡ `MIoU`）  
> **数据**：QaTa-COV19-v2 · test **n=2113**（除非另行注明）  
> 机器可读副本：[`RESULTS_TABLE.csv`](RESULTS_TABLE.csv) · [`RESULTS_TABLE.json`](RESULTS_TABLE.json)

---

## 0. 论文训练协议（对照锚点）

| 项 | 论文 §3.2 | 本仓库默认（`config/training.yaml`） |
|----|-----------|--------------------------------------|
| 图像尺寸 | 224×224 | 224×224 |
| Train / Val / Test | 5716 / 1429 / 2113（原 train 80/20） | 同左 |
| 视觉 / 文本编码器 | ConvNeXt-Tiny + CXR-BERT | 同左（本地 `./lib/...`） |
| 损失 | Dice + CE（DiceCE） | DiceCELoss |
| 优化器 | AdamW | AdamW |
| 学习率 | 3e-4 → cosine → 1e-6 | 3e-4（Lightning 默认调度以代码为准） |
| Batch size | **32** | **16**（显存） |
| 增强 | random zoom 10% | 数据集默认增强 |
| 选点 | — | `val_loss` 最小；patience=20；max_epochs=100 |
| 评估集 | **test**（勿用训练时 val 屏幕输出） | `evaluate.py` → test |

论文 **Our Method（full text）**：Acc **0.9752** · Dice **0.8978** · Jaccard **0.8145**

---

## 1. 主结果：论文对照 + 本机复现 / 重训

同一评估脚本 `evaluate.py`（torchmetrics 全局聚合 Acc/Dice/BinaryJaccard）。

| ID | 方法 / 条件 | 文本 | ckpt | bs | lr | best_epoch | stop_epoch | Acc | Dice | Jaccard | 来源 |
|----|-------------|------|------|---:|---:|-----------:|-----------:|----:|-----:|--------:|------|
| P-Ours | LanGuide（论文 Table 1） | full 三句 | 论文 | 32 | 3e-4 | — | — | 0.9752 | **0.8978** | 0.8145 | 论文 |
| P-LViT | LViT（论文 Table 1） | full | 论文 | — | — | — | — | 0.9624 | 0.8492 | 0.7379 | 论文 |
| P-UNet++ | UNet++（论文 Table 1） | 无 | 论文 | — | — | — | — | 0.9608 | 0.8369 | 0.7196 | 论文 |
| L-Base | 本机 AutoDL 既有权重（非历史 E1） | original `prompt/*.csv` | `base_best.ckpt` | 16 | 3e-4 | 11‡ | ~31 | **0.9780** | **0.9079** | **0.8314** | 2026-12-01 审计可复现 |
| **L-Base32** | **论文协议 bs32 重训** | original `prompt/*.csv` | `base_rt_best.ckpt` | **32** | 3e-4 | **23** | 43 | **0.9777** | **0.9073** | **0.8303** | `outputs/runs/1201_0106_base_rt_bs32` |
| **O-Official** | **干净克隆上游仓库重训+evaluate** | original | `autodl-tmp/.../medseg.ckpt` | **32** | 3e-4 | **23** | 43 | **0.9785** | **0.9104** | **0.8356** | [`OFFICIAL_RERUN.md`](OFFICIAL_RERUN.md) |
| L-Rich | rich 提示重训 | `qata_prompt_enriched/*_rich.csv` | `rich_best.ckpt` | 16 | 3e-4 | **34** | 54 | **0.9777** | **0.9085** | **0.8323** | `.../20261201_003247_...` |
| **E1** | **他服历史基线（文档里的 ~0.89）** | full 三句 | **已丢失** | 16 | 3e-4 | 30 | 50 | 0.9743 | **0.8947** | 0.8094 | `remote_server/.../version_7` |

‡ ckpt 内 best≈epoch 11（`val_loss≈0.193`）；外环约 epoch 31 早停。  
**O-Official**：`/root/autodl-tmp/LanGuideMedSeg-MICCAI2023` 原版训+测，仍 ~0.91 → **非本仓库改动导致虚高**。  
**L-Base32 / L-Base** 同量级，均高于论文 0.8978 / 历史 E1 0.8947（随机性）。逐图平均 Dice≈**0.8385**（旧 base，口径不同）。

---

## 2. 论文扩展表（原文数字，便于并排）

### 2.1 Table 2 — GuideDecoder 层数

| Method | Acc | Dice | Jaccard |
|--------|----:|-----:|--------:|
| w/o text | 0.9610 | 0.8414 | 0.7262 |
| 1 layer | 0.9735 | 0.8920 | 0.8050 |
| 2 layers | 0.9748 | 0.8963 | 0.8132 |
| 3 layers（全文） | 0.9752 | 0.8978 | 0.8144 |

### 2.2 Table 3 — 文本粒度（对应本仓库 E1/E2/E23 叙事）

| Stage of Text Prompt | Acc | Dice | Jaccard | 本仓库近似 |
|----------------------|----:|-----:|--------:|------------|
| w/o text | 0.9610 | 0.8414 | 0.7262 | E23 no_text |
| stage1 + stage2 | 0.9648 | 0.8557 | 0.7479 | nature+quantity |
| stage3（仅方位） | 0.9753 | **0.8981** | 0.8151 | E2 location |
| stage1+2+3（full） | 0.9752 | 0.8978 | 0.8145 | E1 / L-Base |

### 2.2b 官方仓库 Table3 同协议重训（2026-12-06，已全部完成）

协议：`autodl-tmp/LanGuideMedSeg-MICCAI2023` · bs32 · `outputs/official_text_ablation/*/metrics.json`（n_test=2113）。

| 文本条件 | Acc | Dice | mIoU | ckpt |
|----------|----:|-----:|-----:|------|
| notext | 0.9696 | 0.8752 | 0.7780 | `official_notext.ckpt` |
| natqty（性质+数量） | 0.9702 | 0.8789 | 0.7840 | `official_natqty.ckpt` |
| **loc（仅方位）** | **0.9786** | **0.9101** | **0.8350** | `official_loc.ckpt` |
| full（全文） | 0.9781 | 0.9087 | 0.8327 | `official_full.ckpt` |

解读：相对序与论文一致（loc ≈ full ≫ natqty > notext）；绝对 Dice/mIoU 系统性偏高约 +0.01～+0.05。

### 2.3 Table 4 — 训练数据量（论文）

| Method | Acc | Dice | Jaccard |
|--------|----:|-----:|--------:|
| UNet++ 10% | 0.9425 | 0.7706 | 0.6268 |
| Ours 10% | 0.9574 | 0.8312 | 0.7111 |
| UNet++ 100% | 0.9608 | 0.8369 | 0.7196 |
| Ours 15% | 0.9636 | 0.8503 | 0.7395 |
| Ours 25% | 0.9673 | 0.8638 | 0.7602 |
| Ours 50% | 0.9719 | 0.8821 | 0.7891 |
| Ours 100% | 0.9752 | 0.8978 | 0.8145 |

---

## 3. 他服文本消融 / 辅助监督（E / C 系列）

协议：与本仓库一致（bs=16, lr=3e-4, 224, DiceCE, AdamW）；test 集。完整逐条见 [`archive/docs/EXPERIMENT_SUMMARY.md`](archive/docs/EXPERIMENT_SUMMARY.md) / [`archive/docs/EXPERIMENTS.md`](archive/docs/EXPERIMENTS.md)。

| # | 实验 | 文本 / 监督 | Acc | Dice | Jaccard | 备注 |
|---|------|-------------|----:|-----:|--------:|------|
| E1 | full | 完整三句 | — | 0.8947 | 0.8094 | 历史基线（ckpt 已失） |
| E2 | location | 仅方位句 | — | 0.8897 | 0.8014 | ≈论文 stage3 |
| E3 | nature | 仅性质句 | — | 0.8273 | — | |
| E4 | quantity | 仅数量句 | — | 0.8308 | — | |
| E5 | keyword | 结构化关键词 | — | 0.8881 | — | |
| E8 | kw_nature | 性质关键词 | — | 0.8328 | — | |
| E9 | kw_quantity | 数量关键词 | — | 0.8340 | — | |
| E10 | kw_location | 方位关键词 | — | 0.8842 | — | |
| E6 | aux_full | full + 三头辅助 | — | 0.8919 | — | 未提升 |
| E7 | aux_location | location + 辅助 | 0.9713 | 0.8792 | 0.7844 | 未提升 |
| C1 | count_full | full + 连通域回归 | 0.6510 | 0.3641 | 0.2226 | 崩溃 |
| C2 | count_location | location + 连通域回归 | 0.2771 | 0.2441 | 0.1390 | 崩溃 |
| C3 | count_weighted | full + 类加权回归 | 0.6425 | 0.3356 | 0.2017 | 仍崩 |
| C4 | aux_quantity_weighted | full + 数量分类头 | 0.9734 | 0.8904 | 0.8025 | count_acc 91.3% |
| E11 | aux_nature | full + 性质头 | 0.9732 | 0.8896 | 0.8011 | |
| E12 | clip_full | full + CLIP 对齐 | 0.9713 | 0.8825 | 0.7897 | |
| E13 | unfreeze_full | full + 解冻 BERT 末 2 | 0.9737 | 0.8914 | 0.8040 | |
| E14 | multitext_full | full + 多层文本 | 0.9735 | 0.8907 | 0.8029 | |
| E15 | clip_clean | full + 去碎片对齐 | 0.9738 | 0.8922 | 0.8054 | |
| E16 | film_full | full + FiLM | 0.9732 | 0.8913 | 0.8039 | |
| E17 | tanda_full | full + TANDA | 0.9727 | 0.8874 | 0.7976 | |
| E18 | aux_quantity_location | location + 数量头 | 0.9658 | 0.8613 | 0.7564 | 坏组合 |
| E19 | aux_quantity_w10 | full + 数量头 w=1.0 | 0.9725 | 0.8874 | 0.7976 | |
| E20 | aux_quantity_unfreeze | full + 数量头+解冻 | 0.9727 | 0.8869 | 0.7968 | |
| E21 | aux_quantity_multitext | full + 数量头+多层 | 0.9727 | 0.8888 | 0.7999 | |
| E22 | side_gate | full + 侧别门控 | 0.9653 | 0.8486 | 0.7370 | |
| E23 | no_text | 空文本 | 0.9574 | 0.8276 | 0.7059 | 纯视觉下界 |
| E24 | mix_kw | kw+方位句 | 0.9735 | 0.8906 | 0.8028 | |
| E25 | full_rerun | full 复跑 | 0.9731 | 0.8891 | 0.8003 | |
| E26 | full_seed42 | full seed=42 | 0.9741 | 0.8923 | 0.8056 | 标准可比基线 |
| E27 | no_pos | full 去 GuideDecoder PE | **0.9744** | **0.8950** | **0.8100** | 同种子略升 |

---

## 4. Agent 提示 → 真实 LanGuide 分割

**设定**：冻结 `medseg.ckpt`，仅换推理文本；QaTa test n=2113。  
**注意**：此处 Dice/IoU 为 **逐图平均**（`eval_agent_langguide.py`），与 §1 的 torchmetrics **全局** Dice **不可直接等同**（同 ckpt 的 `gt_text` 此处 0.839，§1 的 L-Base 为 0.908）。

| condition | Dice↓ | IoU | 相对 empty ΔDice | 来源 |
|-----------|------:|----:|-----------------:|------|
| empty_generic | 0.497 | 0.361 | 0 | `agent_prompt/runs/eval_langguide_test.json` |
| bad_init | 0.437 | 0.303 | −0.060 | 同上 |
| agent_draft | 0.667 | 0.537 | +0.170 | 同上 |
| **agent_refined** | **0.719** | **0.607** | **+0.222** | 同上 |
| gt_text（上界） | 0.839 | 0.753 | +0.342 | 同上 |

缺口：refined → gt_text ≈ **0.12** Dice。

### 4.1 推理换文（未重训，全量 test n=2113）

| condition | Dice | IoU | 说明 |
|-----------|-----:|----:|------|
| gt_original | 0.841 | 0.756 | 原标注（`base_best.ckpt`，2026-12-03 复测） |
| mask_classic | 0.829 | 0.737 | OOD −0.012 |
| mask_rich | 0.813 | 0.717 | OOD −0.028 |
| mask_sized | 0.802 | 0.707 | OOD −0.039（尺寸句对旧权重更偏） |

来源：`agent_prompt/runs/eval_prompt_variants_sized_test.json`（ckpt=`base_best.ckpt`）。  
对照旧测（`medseg.ckpt`，2026-12-02）：gt 0.839 / classic 0.824 / rich 0.810。  
smoke n=128：`eval_prompt_variants_sized_smoke.json`（同序趋势）。  
**sized 配对重训已完成**：`outputs/runs/1203_2017_sized_bs32` · test Acc **0.9777** / Dice **0.9081** / Jaccard **0.8317**（未超 rich_pct100 0.9122）。

---

## 5. 社区公开对照（文献，非本仓库复现）

| 方法 | 出处 | QaTa Dice（约） | 备注 |
|------|------|----------------:|------|
| LViT | TMI | 83.7% / 论文表 84.9% | 文本标注提供方 |
| LanGuide / Ariadne | MICCAI 2023 | **89.8%** | 本方法论文数 |
| SGSeg（无外部文本推理） | MICCAI 2024 | 87.4% | 与 agent 设定更可比 |
| TGCAM | MICCAI 2024 | 90.6% | |
| MMI-UNet | MICCAI 2024 | 90.9% | |
| Location-Aware + SAM2 | MICCAI 2025 | ≈92.1% | 社区近高点 |

详见 [`agent_prompt/LITERATURE.md`](../agent_prompt/LITERATURE.md)。

---

## 6. 产物路径速查

| 条件 | 关键路径 |
|------|----------|
| L-Base metrics | `experiments/conditions/baseline_qata/runs/20261201_005415_eval_audit_baseline_official_bs8/eval/metrics.json` |
| L-Rich metrics | `experiments/conditions/rich_prompt/runs/20261201_003247_eval_rich_prompt_bs8/eval/metrics.json` |
| Rich 训练 run | `experiments/conditions/rich_prompt/runs/20261130_040936_rich_prompt_legacy_inflight_bs16_lr3e-04/` |
| Agent LanGuide | `agent_prompt/runs/eval_langguide_test.json` |
| Prompt variants（含 sized） | `agent_prompt/runs/eval_prompt_variants_sized_test.json` |
| gran / hier 矩阵 | `outputs/runs/1203_*_{gran_*,hier,hiercos}*/eval/metrics.json` |
| A4000 已完成 metrics 快照 | [`results_snapshots/a4000_20261203/`](results_snapshots/a4000_20261203/) |
| sized / sized_ext | `1203_2017_sized_bs32` (0.9081) · `1203_2230_sized_ext_bs32` (0.9090) |
| hierfull / hierpyr | `1203_2045_hierfull_bs32` (0.9093) · `1203_2055_hierpyr_bs32` (0.9072) |
| slot_precision | `outputs/samples/slot_precision/gran_full_best/metrics.json`（verdict FAIL） |
| crop_ft / crop_swap | `1203_2322_crop_ft_bs32` (0.7018) · `1203_2330_crop_swap_bs32` (0.7187) |
| Follow-on 总览 | 本表 **§9** |
| 消融总表 | `experiments/archive/docs/EXPERIMENT_SUMMARY.md` |
| Run 注册表 | `experiments/REGISTRY.md` |

---

## 7. 文本条件 × 训练数据量（25% / 50% / 100%）

对齐论文 Table 4 精神：子集只切 **train（80/20 后）**；val / test 固定；`subset_seed=42`。  
文本三组：**original (base)** · **mask-rich** · **SSL 增强（draft→冻结分割反馈→refine）**。  
一键并行：`bash scripts/launch_matrix.sh --jobs "…"`（需先 `python scripts/generate_ssl_prompts.py`；旧 `run_pct_matrix*` 见 `misc/archive/scripts/`）。

| ID | 文本 | pct | Acc | Dice | Jaccard | 来源 |
|----|------|----:|----:|-----:|--------:|------|
| base_pct100 | original | 100 | 0.9781 | 0.9097 | 0.8343 | `1203_0107_base_pct100` |
| base_pct50 | original | 50 | 0.9769 | 0.9034 | 0.8239 | `1202_2349_base_pct50` |
| base_pct25 | original | 25 | 0.9752 | 0.8963 | 0.8121 | `1202_2310_base_pct25` |
| rich_pct100 | mask-rich | 100 | 0.9787 | 0.9122 | 0.8386 | `1203_0154_rich_pct100` |
| rich_pct50 | mask-rich | 50 | 0.9772 | 0.9056 | 0.8275 | `1203_0108_rich_pct50` |
| rich_pct25 | mask-rich | 25 | 0.9736 | 0.8940 | 0.8083 | `1203_0108_rich_pct25` |
| ssl_pct100 | SSL refine | 100 | 0.9677 | 0.8715 | 0.7723 | `1203_0359_ssl_pct100` |
| ssl_pct50 | SSL refine | 50 | 0.9674 | 0.8670 | 0.7652 | `1203_0255_ssl_pct50` |
| ssl_pct25 | SSL refine | 25 | 0.9663 | 0.8628 | 0.7587 | `1203_0210_ssl_pct25` |

填数：各 run 的 `eval/metrics.json`（官方 `evaluate.py` test）。Jaccard = `test_MIoU`。

---

## 8. 论文粒度重训 + 分层融合（2026-12-03）

清单与命令见 [`PENDING_RUNS.md`](PENDING_RUNS.md)。协议：各条件**分别重训** + `evaluate.py`（全局 Acc/Dice/Jaccard，bs=32，lr=3e-4，100% train；hier 系列 bs16）。

### 8.1 本机 AutoDL · RTX A4000（`autodl-container-76db429c66`）

| ID | 设定 | Acc | Dice | Jaccard | 来源 |
|----|------|----:|-----:|--------:|------|
| gran_notext | w/o text · bs32 重训 | 0.9704 | 0.8753 | 0.7782 | `1203_1531_gran_notext_bs32` |
| gran_natqty | nature+quantity · bs32 | 0.9697 | 0.8790 | 0.7842 | `1203_1649_gran_natqty_bs32` |
| **gran_loc** | location only · bs32 | **0.9786** | **0.9106** | **0.8358** | `1203_1743_gran_loc_bs32` |
| gran_full | full · bs32 | 0.9778 | 0.9071 | 0.8301 | `1203_1909_gran_full_bs32` |
| hier | 三槽分层注入 decoder | 0.9775 | 0.9070 | 0.8298 | **reuse 4080** `1203_1813_hier` |
| hiercos | hier + cosine/InfoNCE | 0.9761 | 0.9031 | 0.8234 | **reuse 4080** `1203_1837_hiercos` |

### 8.2 新机 · RTX 4080 SUPER（`autodl-container-e0d941905a`，全矩阵已完）

| ID | 设定 | Acc | Dice | Jaccard | 来源 |
|----|------|----:|-----:|--------:|------|
| gran_notext | w/o text · bs32 重训 | 0.9696 | 0.8756 | 0.7787 | `1203_1653_gran_notext_bs32` |
| gran_natqty | nature+quantity · bs32 | 0.9716 | 0.8820 | 0.7888 | `1203_1657_gran_natqty_bs32` |
| **gran_loc** | location only · bs32 | **0.9782** | **0.9092** | **0.8335** | `1203_1657_gran_loc_bs32` |
| gran_full | full · bs32 | 0.9779 | 0.9085 | 0.8323 | `1203_1820_gran_full_bs32` |
| hier | 三槽分层注入 decoder（bs16） | 0.9775 | 0.9070 | 0.8298 | `1203_1813_hier` |
| hiercos | hier + cosine/InfoNCE（bs16） | 0.9761 | 0.9031 | 0.8234 | `1203_1837_hiercos` |

解读（对齐论文 Table 3 趋势）：
- 两机一致：**loc ≈ full ≫ natqty > notext**（方位主导）。
- A4000 loc Dice **0.9106**、4080 loc **0.9092**，均高于论文 stage3（0.898）；相对序一致。
- 4080 上 hier / hiercos 接近 full，**未超过 gran_loc**；cosine 略低于 plain hier。
- 对照同机 L-Base32 / base_pct100（§1/§7，Dice ~0.907–0.910）：gran_loc/full 同量级。

---

## 9. Follow-on（4080 · 2026-12-03/04 已完成）

协议：`evaluate.py` 全局 Acc/Dice/Jaccard · test n=2113 · bs=32（hierfull/hierpyr 同）· lr=3e-4 · 100% train。  
**未完成（仍在跑/排队）**：`gran_natloc` · `gran_qtyloc` · `zone_fields` · `zone_bands` · `zone_grid`。

### 9.1 槽位精度 — 冻结换文（逐图平均 Dice）

ckpt=`gran_full_best` · `outputs/samples/slot_precision/gran_full_best/metrics.json`  
**verdict：FAIL**（`S3_near_full` 未过：S3 0.750 vs full 0.844）

| condition | Dice | IoU |
|-----------|-----:|----:|
| none | 0.7386 | 0.6149 |
| S1 nature | 0.7617 | 0.6488 |
| S2 quantity | 0.7654 | 0.6505 |
| S1+S2 | 0.7347 | 0.6157 |
| S3 location | 0.7498 | 0.6302 |
| S1+S3 | 0.7679 | 0.6696 |
| S2+S3 | 0.7775 | 0.6775 |
| **full** | **0.8438** | **0.7534** |
| shuffle_S1 | 0.8417 | — |
| shuffle_S2 | 0.8424 | — |
| shuffle_S3 | 0.6859 | — |

要点：shuffle_S3 掉点远大于 S1/S2；但单槽 S3 远达不到 full → 冻结 ckpt 下「三槽空间精度阶梯」主张不成立。

### 9.2 单槽 / 扩展粒度重训

| ID | 设定 | Acc | Dice | Jaccard | 来源 |
|----|------|----:|-----:|--------:|------|
| gran_nature | nature-only 重训 | 0.9707 | 0.8808 | 0.7870 | `1203_2224_gran_nature_bs32` |
| gran_quantity | quantity-only 重训 | 0.9707 | 0.8792 | 0.7844 | `1203_2318_gran_quantity_bs32` |
| gran_natloc | nature+loc（G13） | — | — | — | **训练中** |
| gran_qtyloc | qty+loc（G23） | — | — | — | **排队** |

与 §8.2 对照：nature/quantity 重训 ≈ natqty（0.88），仍远低于 loc/full（0.91）。

### 9.3 分层变体 + sized 提示重训

| ID | 设定 | Acc | Dice | Jaccard | 来源 |
|----|------|----:|-----:|--------:|------|
| **hierfull** | hier 全层注入 | **0.9780** | **0.9093** | **0.8336** | `1203_2045_hierfull_bs32` |
| hierpyr | hier 金字塔 | 0.9777 | 0.9072 | 0.8302 | `1203_2055_hierpyr_bs32` |
| sized | mask-sized（cm）重训 | 0.9777 | 0.9081 | 0.8317 | `1203_2017_sized_bs32` |
| **sized_ext** | sized + diffuse extent | **0.9784** | **0.9090** | **0.8332** | `1203_2230_sized_ext_bs32` |
| **stage4** | 第4 GuideDecoder 56→112 | 0.9778 | **0.9079** | 0.8314 | `1204_0232_stage4` |

解读：hierfull / sized_ext ≈ gran_loc / base（~0.909），**未超过** rich_pct100 **0.9122**；sized≈sized_ext（extent 几乎无增益）。

### 9.4 实例 crop（旧协议 · **作废对照**）

| ID | 设定 | Acc | Dice | Jaccard | 来源 |
|----|------|----:|-----:|--------:|------|
| crop_ft ‡ | 直接 crop + freeze（无 warmup） | 0.9035 | 0.7018 | 0.5406 | `1203_2322_crop_ft_bs32` |
| crop_swap ‡ | 直接 crop+swap + freeze | 0.9119 | 0.7187 | 0.5609 | `1203_2330_crop_swap_bs32` |

‡ **协议错误，不计入结论**：应从稳定全图训练再切 crop。正确协议见 `config/training_crop_{ft,swap}.yaml`（`crop_warmup_epochs=20` → 再 crop；默认不 freeze）。重跑排队，等当前 GPU 任务空出。

### 9.5 已完成结果一览（按 Dice 降序，本机 4080）

| ID | Dice | Acc | Jaccard | 族 |
|----|-----:|----:|--------:|-----|
| rich_pct100 | **0.9122** | 0.9787 | 0.8386 | pct 矩阵 |
| base_pct100 | 0.9097 | 0.9781 | 0.8343 | pct 矩阵 |
| hierfull | 0.9093 | 0.9780 | 0.8336 | hier |
| gran_loc | 0.9092 | 0.9782 | 0.8335 | gran |
| sized_ext | 0.9090 | 0.9784 | 0.8332 | sized |
| gran_full | 0.9085 | 0.9779 | 0.8323 | gran |
| sized | 0.9081 | 0.9777 | 0.8317 | sized |
| hierpyr | 0.9072 | 0.9777 | 0.8302 | hier |
| hier | 0.9070 | 0.9775 | 0.8298 | hier |
| rich_pct50 | 0.9056 | 0.9772 | 0.8275 | pct |
| base_pct50 | 0.9034 | 0.9769 | 0.8239 | pct |
| hiercos | 0.9031 | 0.9761 | 0.8234 | hier |
| base_pct25 | 0.8963 | 0.9752 | 0.8121 | pct |
| rich_pct25 | 0.8940 | 0.9736 | 0.8083 | pct |
| gran_natqty | 0.8820 | 0.9716 | 0.7888 | gran |
| gran_nature | 0.8808 | 0.9707 | 0.7870 | slot 重训 |
| gran_quantity | 0.8792 | 0.9707 | 0.7844 | slot 重训 |
| gran_notext | 0.8756 | 0.9696 | 0.7787 | gran |
| ssl_pct100 | 0.8715 | 0.9677 | 0.7723 | ssl v0 |
| ssl_pct50 | 0.8670 | 0.9674 | 0.7652 | ssl v0 |
| ssl_pct25 | 0.8628 | 0.9663 | 0.7587 | ssl v0 |
| crop_swap ‡ | 0.7187 | 0.9119 | 0.5609 | crop（作废） |
| crop_ft ‡ | 0.7018 | 0.9035 | 0.5406 | crop（作废） |

---

## 11. 少数据粒度（P0 · pct25，2026-12-04）

协议：`train_data_pct=25` · `subset_seed=42` · bs=32 · 只切 train · test n=2113 · `bash scripts/run_gran_pct.sh`。  
主报 **ΔDice vs `base_pct25` / `gran_notext_pct25`**；100% 同差（4080）：`gran_loc−notext ≈ 0.0336`。

| ID | Acc | Dice | Jaccard | Δ vs base_pct25 | Δ vs notext_pct25 | 来源 |
|----|----:|-----:|--------:|----------------:|------------------:|------|
| base_pct25（锚） | 0.9752 | **0.8963** | 0.8121 | 0 | — | `1202_2310_base_pct25` |
| rich_pct25（锚） | 0.9736 | 0.8940 | 0.8083 | −0.0023 | — | `1203_0108_rich_pct25` |
| gran_notext_pct25 | 0.9662 | **0.8631** | 0.7592 | −0.0332 | 0 | `1204_1436_gran_notext_pct25_bs32` |
| **gran_loc_pct25** | **0.9760** | **0.9002** | **0.8185** | **+0.0039** | **+0.0371** | `1204_1506_gran_loc_pct25_bs32` |
| gran_full_pct25 | — | — | — | — | — | eval 中 / backlog |
| stage4_pct25 等 | — | — | — | — | — | `launch_matrix.sh --preset backlog25` |

解读（初步）：loc−notext gap25≈**0.037**（100%≈0.034）略放大；loc vs base 仅 +0.004（未过 0.005 硬门槛，但仍继续跑满 backlog）。  
并行入口：`bash scripts/launch_matrix.sh --preset backlog25`（按显存+磁盘调度）。

---

## 12. Exp1 · 文本体系扩展（1a–1d 训练中）

协议见 [`EXP1_TEXT_EXT.md`](EXP1_TEXT_EXT.md)。多族 CSV：`data/qata_prompt_exp1_families/`。  
套件：`bash scripts/run_exp1_suite.sh`（串行 1a→1d）。主报 **location** Dice；另有按族分组 + NegEval。

| Exp | prompt 族 | Acc | Dice | Jaccard | HD95 | NegEval | 状态 |
|-----|-----------|----:|-----:|--------:|-----:|--------:|------|
| **Exp1a** | location | **0.9779** | **0.9083** | **0.8320** | **18.22** | 0.00 | done · `exp1a_loc.json` |
| Exp1b | location+disease | — | — | — | — | — | training（~ep43） |
| Exp1c | location+opacity | — | — | — | — | — | training（并行） |
| Exp1d | full+neg15% | — | — | — | — | — | 等显存空档启动 |
| L-Base（旧对照） | location | 0.9780 | 0.9079 | 0.8314 | — | — | `base_best.ckpt` |

并行：`MAX_PARALLEL=2` · `scripts/run_exp1_parallel.sh` · watcher `scripts/watch_exp1_parallel.sh`。

---


## 14. Exp2 · Vision 初始化对照（进行中）

协议见 [`EXP2_VISION_INIT.md`](EXP2_VISION_INIT.md)。文本固定 **Exp1a location**；只改 `vision_init`。

| ID | Init | Acc | Dice | Jaccard | HD95 | ΔDice vs A1 | 状态 |
|----|------|----:|-----:|--------:|-----:|------------:|------|
| A0 | random | — | — | — | — | — | 排队等 GPU |
| **A1** | ImageNet | **0.9779** | **0.9083** | **0.8320** | **18.22** | 0 | = Exp1a 复用 |
| A2 | medical | — | — | — | — | — | **跳过**（无 ConvNeXt-Tiny 医学权重） |
| A3 | IN→stat-reinit | — | — | — | — | — | 排队等 GPU |

并行入口：`bash scripts/run_exp2_parallel.sh`（与 Exp1 争用显存时自动等待）。



## 15. Exp3 · 自然 referring 混合（排队）

协议 [`EXP3_REFER_MIX.md`](EXP3_REFER_MIX.md)。固定 Exp1a 文本 + Exp2-A1 ImageNet。  
数据：离线 **synth referring 最小包**（RefCOCO 外网不可达）；评估仅 QaTa test。

| Mix | Acc | Dice | Jaccard | HD95 | Δ vs 0% | 状态 |
|----:|----:|-----:|--------:|-----:|--------:|------|
| 0% | 0.9779 | 0.9083 | 0.8320 | 18.22 | 0 | = Exp2-A1 |
| 5% | — | — | — | — | — | 排队 |
| 15% | — | — | — | — | — | 排队 |
| 25% | — | — | — | — | — | 排队 |

入口：`bash scripts/run_exp3_parallel.sh`



## 16. Exp4 · GuideDecoder 消融（排队）

协议 [`EXP4_DECODER.md`](EXP4_DECODER.md)。固定 Exp1a + ImageNet + mix00。

| 变体 | #Guide | Params | Dice | HD95 | 状态 |
|------|-------:|-------:|-----:|-----:|------|
| D1 | 1 | 146,777,429 | — | — | 排队 |
| D2 | 2 | 148,258,818 | — | — | 排队 |
| D3 | 3 | 153,580,891 | 0.9083 | 18.22 | =Exp1a |
| D3+skipfuse | 3 | 158,809,051 | — | — | 排队 |
| D3+skipfuse+bias | 3 | 158,810,587 | — | — | 排队 |

入口：`bash scripts/run_exp4_parallel.sh`


## 17. Exp5 · 文本压力 / 可控性

协议 [`EXP5_TEXT_STRESS.md`](EXP5_TEXT_STRESS.md) · 汇总 [`FINAL_RECOMMENDATION.md`](FINAL_RECOMMENDATION.md)

| 指标 | Baseline Exp1a |
|------|----------------|
| cross-prompt IoU | 0.814 |
| pneu↔airspace IoU | 0.972 |
| Neg empty-acc | 0.000 |
| failure_rate | 0.333 |
| 结论 | 弱–中等文本敏感；负样本失效 → textfix 排队 |

失败图：`experiments/figures/exp5/` · 修复：`bash scripts/run_exp5_textfix.sh`

## 13. 更新说明

- 2026-12-01：写入本总表；补跑 L-Base test；收录 L-Rich（best epoch 34 / stop 54）与 agent / 消融全量。
- 2026-12-02：补全 `eval_prompt_variants` 全量 test（n=2113）；torch 升级为 1.12.1+cu113（适配 RTX 3090）。
- 2026-12-02：接入 SSL 提示生成 + `train_data_pct`；矩阵见 §7。
- 2026-12-03：并行跑剩余矩阵格（rich/ssl × pct + base_pct100）；已填 §7。
- 2026-12-03：§8 新机 4080 gran+hier **已填**；本机 A4000 **gran_* 四格已填**；hier/hiercos **复用 4080、本机停跑**。
- 2026-12-04：§9 收录 slot_precision / 单槽重训 / hierfull·hierpyr / sized·sized_ext / crop_ft·crop_swap；附 Dice 总览。
- 2026-12-04：**P0 切少数据**；新增少数据节；脚本收敛为 `launch_matrix.sh` + `eval_cxas_lung_gate.py`。
- 2026-12-07：启动 **Exp1 文本体系扩展**（§12 · `EXP1_TEXT_EXT.md`）。
- 2026-12-07：启动 **Exp2 Vision 初始化对照**（§14 · `EXP2_VISION_INIT.md`）；A2 跳过。
- 再生 CSV/JSON：`python scripts/export_results_table.py`。
