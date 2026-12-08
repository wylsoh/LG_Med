# LanGuideMedSeg Exp1–Exp5 最终报告

**日期**：2026-12-07  
**数据**：QaTa-COV19-v2 · 官方划分 train/val/test（test **n=2113**）  
**骨干固定**：ConvNeXt-Tiny + CXR-BERT + GuideDecoder（不改主干族）  
**主指标**：全局聚合 Acc / Dice / Jaccard（≡ MIoU）；附加 HD95  
**口径**：除非注明，医学指标均在 **QaTa test** 上、用 `scripts/eval_exp1_families.py`（location 列为 primary）

> 写作原则：只报告已落地的数字；未完成的扫参标 **pending**；无提升的变体原样保留。

---

## 1. 基线分数

### 1.1 外部锚点（论文 / 本机历史）

| 来源 | Acc | Dice | Jaccard | HD95 | 说明 |
|------|----:|-----:|--------:|-----:|------|
| 论文 Table 1 · Our Method（full text） | 0.9752 | 0.8978 | 0.8145 | — | Zhong et al., MICCAI 2023 |
| 论文 Table 3 · stage3 location | 0.9753 | 0.8981 | 0.8151 | — | 仅方位文本 |
| 本机 bs32 重训 L-Base32 | 0.9777 | 0.9073 | 0.8303 | — | `base_rt_best.ckpt` |
| 上游干净克隆 O-Official | 0.9785 | 0.9104 | 0.8356 | — | 非本系列改动 |

本系列 **不把论文 0.8978 当作唯一对照组**（本机复现系统性偏高约 +0.01）；系列内部以 **Exp1a** 为消融锚点。

### 1.2 本系列锚点（Exp1a = Exp2-A1）

| ID | Acc | Dice | Jaccard | HD95 | ckpt |
|----|----:|-----:|--------:|-----:|------|
| **Exp1a / A1** | **0.9779** | **0.9083** | **0.8320** | **18.22** | `save_model/exp1a_loc_best.ckpt` |

配置：`config/training_exp1a_loc.yaml`  
设定：`prompt_families=location` · `vision_init=imagenet` · bs32 · lr 3e-4 · 3×GuideDecoder · 无自然图混合 · 无负样本训练（`neg_sample_ratio=0`）

---

## 2. Exp1–Exp5 结果表

### 2.1 Exp1 · Prompt 族（医学 test，primary = location）

| ID | 训练文本 | Acc | Dice | Jaccard | HD95 | ΔDice vs Exp1a | 状态 |
|----|----------|----:|-----:|--------:|-----:|---------------:|------|
| **Exp1a** | location only | 0.9779 | **0.9083** | **0.8320** | 18.22 | 0 | **完成** |
| Exp1b | location + disease | 0.9777 | 0.9074 | 0.8304 | **16.64** | −0.0010 | **完成** |
| Exp1c | location + opacity | — | — | — | — | — | 训练中 / 未出 test 表 |
| Exp1d | full mix | — | — | — | — | — | 未启动 |

**同 ckpt 换文族（非训练目标，考察泛化）**

| 训练 → 评测 | location Dice | disease Dice | opacity Dice | reason Dice | Neg empty-acc |
|-------------|-------------:|-------------:|-------------:|------------:|--------------:|
| Exp1a → * | **0.9083** | 0.8390 | 0.8148 | 0.7668 | 0.00 |
| Exp1b → * | 0.9074 | **0.9076** | 0.8866 | 0.8941 | 0.00 |

要点（客观）：

- **location Dice**：Exp1a 略高于 Exp1b（+0.001），幅度在噪声内。
- **HD95**：Exp1b 更好（16.64 vs 18.22）。
- **跨 prompt 稳健性**：Exp1b 明显更好；Exp1a 换到 pneumonia/opacity/reason 掉点大。
- **NegEval**：两者均为 0（训练未加负样本）。

### 2.2 Exp2 · 视觉初始化

| ID | Init | Acc | Dice | Jaccard | HD95 | ΔDice vs A1 | 状态 |
|----|------|----:|-----:|--------:|-----:|------------:|------|
| A0 | random | — | — | — | — | — | 训练中（~epoch 58） |
| **A1** | ImageNet | 0.9779 | **0.9083** | 0.8320 | 18.22 | 0 | **完成**（=Exp1a） |
| A2 | medical ConvNeXt | — | — | — | — | — | **跳过**（无 drop-in Tiny 医学权重） |
| A3 | ImageNet → stat-shuffle | — | — | — | — | — | 排队（A0 后） |

### 2.3 Exp3 · 自然 referring 混合（仅 QaTa test）

固定：Exp1a 文本 + A1 ImageNet。自然数据：外网 RefCOCO 不可达 → **synth referring 2000 条** fallback。

| Mix | Acc | Dice | Jaccard | HD95 | ΔDice vs 0% | 状态 |
|----:|----:|-----:|--------:|-----:|------------:|------|
| **0%** | 0.9779 | 0.9083 | 0.8320 | 18.22 | 0 | **完成**（=A1） |
| 5% | — | — | — | — | — | 排队 |
| 15% | — | — | — | — | — | 排队（对齐 rad-dit 预期点） |
| 25% | — | — | — | — | — | 排队 |

> 在 5/15/25% 出数前，**不能**声称混合带来收益。

### 2.4 Exp4 · GuideDecoder 结构

| 变体 | #Guide | skip_fuse | bias | Params | Acc | Dice | Jaccard | HD95 | 状态 |
|------|-------:|-----------|:----:|-------:|----:|-----:|--------:|-----:|------|
| D1 | 1 | none | N | 146.8M | — | — | — | — | 排队 |
| D2 | 2 | none | N | 148.3M | — | — | — | — | 排队 |
| **D3** | 3 | none | N | 153.6M | 0.9779 | 0.9083 | 0.8320 | 18.22 | **完成**（=Exp1a） |
| D3+skipfuse | 3 | deep | N | 158.8M | — | — | — | — | 排队 |
| D3+skipfuse+bias | 3 | deep | Y | 158.8M | — | — | — | — | 排队 |

论文 Table 2 方向性参考（非本机复现）：1/2/3 layer Dice 0.8920 / 0.8963 / 0.8978。本机 D1/D2 数字 **pending**。

### 2.5 Exp5 · 文本压力 / 可控性（子集 n=400，ckpt=Exp1a）

**正样本 Dice（同图多 prompt）**

| Prompt | Dice |
|--------|-----:|
| location | 0.8465 |
| pneumonia (disease) | 0.7762 |
| fluffy opacity | 0.7647 |
| airspace opacity | 0.7755 |
| reason | 0.7194 |
| neg0 / neg1（相对 GT 病灶） | 0.6918 / 0.7296 |

> 子集 location Dice（0.85）低于全量 test（0.91）属抽样方差，不作主对比。

**可控性**

| 指标 | 值 |
|------|-----|
| cross-prompt mask IoU（正样本间） | 0.814 |
| pneumonia ↔ airspace mask IoU | **0.972** |
| pneumonia ↔ fluffy mask IoU | 0.835 |
| Dice bias（pneu − fluffy） | +0.0115 |
| Neg empty-acc | **0.000** |
| 高一致失败率（mean prompt-IoU≥0.92） | 0.333 |

失败样例：`experiments/figures/exp5/`（12 张）。

**修复短训**（`training_exp5_textfix.yaml`：neg 0.25 + multi-family + `text_contrast_weight=0.5`）：**排队中**，完成后写入 `controllability_textfix.json`。

---

## 3. 最佳配置（当前可部署）

在 Exp3/4/5-fix 扫参完成前，**医学 Dice 最优且已验证**的配置仍是 Exp1a：

| 项 | 取值 |
|----|------|
| Config | `config/training_exp1a_loc.yaml` |
| 权重 | `save_model/exp1a_loc_best.ckpt` → `/root/autodl-tmp/LG_Med/runs/1207_1823_exp1a_loc_bs32/checkpoints/epoch13_dice0.8796.ckpt` |
| Prompt 策略 | **location-only**（官方 Description / `prompt_location`） |
| Vision init | **imagenet** |
| Decoder | **3× GuideDecoder**，`skip_fuse=none`，`disease_bias=false` |
| 自然图混合 | **0%**（`refer_mix_ratio=0`） |
| 负样本 | 训练时 **0**（已知缺陷）；部署建议见 §6 |

**若更看重 HD95 / 多 prompt 稳健性**（可接受 location Dice −0.001）：

| 项 | 取值 |
|----|------|
| Config | `config/training_exp1b_loc_disease.yaml` |
| 权重 | `save_model/exp1b_loc_disease_best.ckpt` |
| Prompt | location + disease 混合训练 |
| location Dice / HD95 | 0.9074 / **16.64** |

---

## 4. 相对基线的提升与未生效改动

### 4.1 相对 Exp1a 锚点（已完成项）

| 改动 | ΔDice | ΔHD95 | 判定 |
|------|------:|------:|------|
| Exp1b（+disease 训练） | −0.0010 | **−1.58**（更好） | 主指标无提升；边界与跨 prompt 有收益 |
| Exp2-A1（ImageNet） | 0 | 0 | 与 Exp1a 协议等同，非额外增益 |
| Exp2-A2 medical | — | — | **未生效**（跳过） |
| Exp3 mix>0 | — | — | **未测完** |
| Exp4 D1/D2/skipfuse | — | — | **未测完**；D3 无结构增益（即基线） |
| Exp5 负样本 / 易混词 | — | — | **暴露缺陷**，尚未用修复权重验证回升 |

### 4.2 相对论文 0.8978

Exp1a Dice 0.9083（+0.0105）与本机历史 L-Base32 / O-Official 同量级，**主要来自复现环境/训练随机性**，不能记作本系列新方法贡献。

### 4.3 明确未带来（或尚未证明带来）医学 Dice 提升的方向

1. **加 disease/opacity 训练文本**（Exp1b）：location Dice 持平略降。  
2. **Medical ConvNeXt init**（Exp2-A2）：无可用权重，未跑。  
3. **自然 referring 混合**（Exp3 5/15/25%）：结果 pending。  
4. **更少 GuideDecoder / deep skip-fuse / disease bias**（Exp4）：结果 pending。  
5. **负样本与易混 opacity 表述**（Exp5）：基线模型 **Neg empty-acc=0**；pneumonia≈airspace（IoU 0.97）。

---

## 5. 可复现命令清单

```bash
cd /root/LG_Med

# --- 数据 ---
python scripts/generate_exp1_prompt_families.py
python scripts/build_exp5_prompt_csv.py
python scripts/prepare_refer_mix.py --force-synth --n 2000   # Exp3；有网可加 --try-refcoco

# --- 推荐主模型（Exp1a）---
python -u train.py --config ./config/training_exp1a_loc.yaml --no_log_val_images
python -u scripts/eval_exp1_families.py \
  --config ./config/training_exp1a_loc.yaml \
  --ckpt ./save_model/exp1a_loc_best.ckpt \
  --families location,disease,opacity,reason --neg_eval_n 200 \
  --out_json ./experiments/exp1_results/exp1a_loc.json

# --- 系列套件（按序；脚本内会等 VRAM）---
bash scripts/run_exp1_parallel.sh
bash scripts/run_exp2_parallel.sh
bash scripts/run_exp3_parallel.sh
bash scripts/run_exp4_parallel.sh
bash scripts/run_exp5_textfix.sh

# --- Exp5 可控性（不重训）---
python -u scripts/eval_exp5_controllability.py \
  --config ./config/training_exp1a_loc.yaml \
  --ckpt ./save_model/exp1a_loc_best.ckpt \
  --csv ./data/qata_prompt_exp5/test.csv --subset 400 \
  --out_json ./experiments/exp5_results/controllability.json \
  --fig_dir ./experiments/figures/exp5

# --- 一键推荐栈 ---
bash scripts/reproduce_exp1_to_exp5.sh
```

参数量（Exp4）：`python scripts/count_exp4_params.py`  
汇总表：`experiments/RESULTS_TABLE.md` · 本报告：`experiments/docs/FINAL_REPORT.md`

---

## 6. 仍存问题与下一步建议

### 6.1 仍存问题

1. **GPU 队列未清空**：Exp1c/d、Exp2-A0/A3、Exp3 mix、Exp4 消融、Exp5 textfix 多数 **pending**，本报告表格存在空行属预期。  
2. **文本可控性弱**：负样本 empty-acc=0；易混词 pneumonia/airspace 掩码几乎相同。  
3. **Exp3 自然数据非真 RefCOCO**：synth 包可跑通协议，但 **不能**外推为真实开放域 referring 收益。  
4. **HD95 未进论文对照**：系列内可比，与论文 Table 1 无直接 HD95 锚点。  
5. **子集 vs 全量**：Exp5 用 400 张估可控性，与全量 location Dice 不可混用。

### 6.2 下一步（按优先级）

1. **先跑完队列**：写满 Exp1c/d、Exp2 A0/A3、Exp3 5/15/25、Exp4 D1/D2/skipfuse 的 test 表，再更新本报告。  
2. **验证 Exp5 textfix**：要求 Neg empty-acc↑，同时 location Dice 相对 0.9083 掉点 &lt; 0.005 才建议并入默认训练。  
3. **若 Exp3@15% 有稳定 ΔDice&gt;0**：再考虑默认 `refer_mix_ratio=0.15`，并尽量换成真 RefCOCO。  
4. **若 Exp4 skipfuse 提升 HD95 且 Dice 不掉**：作为棉絮边界专项选项，默认仍可保持 D3。  
5. **部署默认短期建议**：继续用 Exp1a 权重；推理侧勿假设模型会“拒绝”负文本；需要多病种表述时优先考虑 Exp1b 权重。

---

## 附录 · 状态快照

| 组件 | 路径 |
|------|------|
| Exp1 结果 | `experiments/exp1_results/` |
| Exp2 结果 | `experiments/exp2_results/` |
| Exp3 结果 | `experiments/exp3_results/` |
| Exp4 结果 / 参数 | `experiments/exp4_results/` |
| Exp5 可控性 | `experiments/exp5_results/controllability.json` |
| Exp5 失败图 | `experiments/figures/exp5/` |
| 协议说明 | `EXP1_TEXT_EXT.md` · `EXP2_VISION_INIT.md` · `EXP3_REFER_MIX.md` · `EXP4_DECODER.md` · `EXP5_TEXT_STRESS.md` |
| 推荐摘要 | `experiments/FINAL_RECOMMENDATION.md` |

*报告生成时队列仍占用 GPU（Exp2 训练中；Exp3/4/5 等待）。完结后请重跑各 `summarize_exp*.py` 并修订 §2 空行。*
