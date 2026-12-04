# 后续实验与研读规划（解剖引导 / 错误文本 / 小灶 / 待跑队列）

> 更新：2026-12-04 · **P0 已切到少数据** · 面向 MICCAI / ICCV / TMI 叙事  
> 原则：**做得多 ≠ 没有空间**；找主流工作的 **limitation / 未覆盖设定**，用你们已有证据（loc 主导、tiny 漏检、shuffle_S3 伤）卡切口。  
> **优先方向（已确认）**：**P0=少数据重部（pct25→门槛→pct50/stage4）**；**P1=CXAS 后处理门控**（不占训时）→ [`ANATOMY_GUIDED.md`](ANATOMY_GUIDED.md)；错误文本/小灶并行，GAN 靠后。

---

## 0. 一句话主线（建议）

**在 LanGuide/QaTa 上，把难涨点方法默认放到 25%/50% 少标注场次评数据效率（主报 ΔDice vs 同 pct base/notext）；CXAS 解剖门控作无重训后处理；再补错误文本压力测试与小灶召回——而不仅刷 100% 正确提示下的平均 Dice。**

---

## 1. 尚未跑完 / 待重跑实验队列

| 优先级 | 实验 | 状态（2026-12-04） | 说明 / 命令 |
|--------|------|-------------------|-------------|
| **P0** | **`gran_{notext,loc,full}_pct25`** | **训练中** | `bash scripts/run_gran_pct.sh 25 notext loc full` |
| **P0·门控** | Wave2：`stage4_pct25` + 赢家 `*_pct50` | 等 Wave1 | `bash scripts/launch_matrix.sh --jobs "stage4_pct25\|./config/training_stage4.yaml\|25"` |
| **P1** | **CXAS ∩lung 后处理** | 脚本就绪 | `scripts/eval_cxas_lung_gate.py`（套 `*_pct25` ckpt） |
| 已出数 | `zone_*` / gran / hier @100% | 收束 | 停开新 100% 提示刷点 |
| 条件触发 | sized/zone/crop @pct25 | 默认不开 | 仅 Wave1 loc 线有故事时 1–2 格 |
| 稍后 | Phase A `flip_lat` / mismatch | 待开 | 与 CXAS occupancy 共用负样本 |
| 延后 | GAN / Fig.5 / SSL v2 / 100% hier | 延后 | — |

```bash
# Wave1（少数据粒度）— 按显存并行（4090≈3–4×bs32）
bash scripts/run_gran_pct_parallel.sh 25 notext loc full
# 串行备用：bash scripts/run_gran_pct.sh 25 notext loc full
# Wave2（按 ΔDice 门槛自动挂 stage4_pct25 + 赢家 pct50 + CXAS gate）
bash scripts/launch_matrix.sh --preset backlog25

# crop 两阶段若开：优先 pct25
python -u train.py --config ./config/training_crop_ft.yaml \
  --exp_name crop_ft_v2_pct25 --train_data_pct 25 --subset_seed 42 --no_log_val_images
```

**锚点对照（全局 test Dice）**：`rich_pct100=0.9122` · `base_pct100=0.9097` · `base_pct25=0.8963` · `rich_pct25=0.8940` · `gran_loc@100%=0.9092` · `gran_notext@100%=0.8756`。

---

## 2. 新方向实验规划（含你的想法）

### 2.1 Phase A — 评测协议先立住（几乎不改模型，1–2 天）

在冻结 `rich_pct100` / `gran_full` / `base_pct100` 上统一跑：

| 条件 ID | 文本操作 | 要报的指标 |
|---------|----------|------------|
| `gt` | 原标注 | Dice / 分层 Dice |
| `empty` | 空文本 | 同上 |
| `drop_loc` / `drop_qty` / `drop_nat` | 缺槽（对齐 ARSeg） | 同上 |
| `flip_lat` | left↔right 互换 | Dice + **侧别错误率** |
| `wrong_qty` | one↔two / many | Dice + count 偏差 |
| `shuffle_S3` | 已有 slot 实验 | 复用 |
| `mismatch` | 图像 A + 文本 B（随机配对） | Dice 应崩；作一致性负样本 |

分层：**tiny&lt;2% / small 2–5% / unilateral / bilateral**（已有 `outputs/samples/hard_cases_rich_pct100/`）。

产出：`outputs/samples/prompt_safety_* /metrics.json` + 表「错误文本比缺文本更危险」。

### 2.2 Phase B — 文本–图像不一致检测（你提的「分割结果能看出有问题」）

**目标**：不只分割，还要输出 **consistency score / reject**。

可行信号（由易到难）：

1. **双路分歧**：同一图像跑 `gt_text` vs `empty`（或 vs `flip_lat`），mask Dice 差 / 面积差大 → 可疑。  
2. **几何–文本校验**：从预测 mask 反推 laterality / n_cc / zones（现有 `agent_prompt/features.py`），与解析出的文本槽比对 → 不一致则拒识。  
3. **学习型判别器**：输入 (image, text_embed, pred_mask) → 二分类「匹配/不匹配」。

指标：AUROC（匹配 vs flip_lat/mismatch）、拒识后剩余样本的 Dice、tiny 子集上的漏检是否下降。

这比纯 GAN 更贴「能看出分割有问题」；可与 Phase C 共用标签。

### 2.3 Phase C — 对抗 / GAN 思路（你的想法，建议改成「可控对抗」）

经典图像 GAN 对「错误文本辨别」不是最直接；更贴顶会叙事的三种变体：

| 方案 | 想法 | 注意 |
|------|------|------|
| **C1 文本对抗训练** | 训练 batch 混入 `flip_lat` / `mismatch`；主损失仍对齐 **正确 GT mask**（逼模型忽略错误方位）或加辅助头预测「文本是否可信」 | 与「盲从文本」对抗；要报 flip_lat 下 Dice 是否回升 |
| **C2 GAN/对抗判别器** | Generator=分割器；Discriminator 判断 (I,T,M) 是否语义一致；对错误 T 希望 D 检出，G 学到一致时才敢信文本 | 稳定难；先做小规模；可先用 BCE 判别器再上 GAN |
| **C3 梯度对抗文本** | 在 embedding 空间对 text 做 PGD，使分割偏离 GT，再对抗训练 | 更「对抗鲁棒」叙事；参考 VL 攻击文 |

**建议顺序（已调）**：**解剖 R1（CXAS）** → 用 occupancy 做 B2 强基线 → Phase A 压力测试补全 → C1 混训（可选）→ GAN 最后。

### 2.4 Phase D — 小灶专用（与解剖并行，不挡主线）

1. **stage4**（112 文本引导，主看 tiny）  
2. **逆面积 loss**（MICCAI 2020 Inverse Weighting）  
3. **crop 两阶段**（全图 warmup → 实例块）  
4. 分层报告：全局 Dice + tiny Dice + unilateral Recall  

解剖门控主要减肺外假阳；tiny 召回仍靠本 Phase。

### 2.5 Phase E — 少数据重部（难涨点改进的默认评测场）

**动机**：100% train 时全局 Dice 已 ~0.91，很多改动（sized / zone 文案 / hier / rich vs base）Δ&lt;0.01，容易被判「没用」。LanGuide 原文与 MMI 等也强调**少标注时多模态优势更大**——难涨点方法应改在 **25% / 50%** 下报告，而不是只盯满数据刷点。

**已有锚点**（`RESULTS_TABLE` §7，同 seed=42）：

| | 100% | 50% | 25% |
|--|-----:|----:|----:|
| base | 0.9097 | 0.9034 | 0.8963 |
| rich | 0.9122 | 0.9056 | 0.8940 |

→ rich 在满数据微赢、**25% 并未放大**（甚至略差）——说明「少数据」不是自动涨点，要选**真正提供归纳偏置**的改动（方位文本、解剖门控、小灶结构），而不是更花的文案。

**建议优先在 pct25（必要则加 pct50）重跑/新跑**：

| 方法 | 100% 现状 | 少数据假说 |
|------|-----------|------------|
| `gran_loc` vs `gran_notext` / `gran_full` | loc≈full≫notext | **缺口应拉大**；最值得先跑 |
| CXAS 门控（冻结核） | 未做 | 无重训；在 base/rich_pct25 预测上直接 ∩lung |
| `stage4` | 未做 | 小灶+少数据双重难；对照 `base_pct25` |
| `sized` / `zone_fields` | 100% 未超 base | 仅当 loc 线在 25% 有故事后再抽 1–2 格验证 |
| hier / crop_v2 | 弱/作废 | 低优先级；crop 若做也用 pct25 |

协议：与现有 pct 矩阵一致——只切 train、`subset_seed=42`、val/test 固定；主报 **ΔDice vs 同 pct 的 base/notext**，不要只报绝对 Dice。

### 2.6 时间线（解剖 + 少数据）

```
Week 1:  CXAS 门控/occupancy；收尾 qtyloc；GPU 空 → gran_loc/notext/full @ pct25（或 stage4@25）
Week 2:  Phase B2 + Phase A；少数据表写入 RESULTS；related work
Week 3:  视 25% 结果决定 sized/zone 是否值得 pct25；C1 可选
Week 4+: crop_v2 / 论文图；GAN 靠后
```

---

## 3. 文献清单（可直接打开的 PDF / HTML）

### 3.1 必读 · MICCAI / ICCV / TMI（QaTa 与文本引导）

| 文献 | 会议/期刊 | PDF |
|------|-----------|-----|
| LViT | IEEE TMI 2024 | https://arxiv.org/pdf/2206.14718.pdf |
| LanGuide / Ariadne’s Thread | MICCAI 2023 | https://arxiv.org/pdf/2307.03942.pdf |
| SGSeg（无外部文本推理） | MICCAI 2024 | https://papers.miccai.org/miccai-2024/paper/0556_paper.pdf · https://arxiv.org/pdf/2409.04758.pdf |
| TGCAM | MICCAI 2024 | https://papers.miccai.org/miccai-2024/paper/2599_paper.pdf |
| MMI-UNet | MICCAI 2024 | https://papers.miccai.org/miccai-2024/paper/2773_paper.pdf |
| ABP | MICCAI 2024 | https://papers.miccai.org/miccai-2024/paper/1674_paper.pdf |
| TextMatch（半监督+文本） | MICCAI 2024 | https://papers.miccai.org/miccai-2024/paper/0960_paper.pdf |
| ARSeg（**不完整**提示） | MICCAI 2025 | https://papers.miccai.org/miccai-2025/paper/3688_paper.pdf |
| ViTexNet | MICCAI 2025 | https://papers.miccai.org/miccai-2025/paper/3769_paper.pdf |
| Location-Aware + SAM2 | MICCAI 2025 | https://papers.miccai.org/miccai-2025/paper/2608_paper.pdf |
| Your Left!（VLM 左右失败） | MICCAI 2025 | https://papers.miccai.org/miccai-2025/paper/0530_paper.pdf |
| ProLearn（少文本/去依赖） | ICCV 2025 | https://openaccess.thecvf.com/content/ICCV2025/papers/Ye_Alleviating_Textual_Reliance_in_Medical_Language-guided_Segmentation_via_Prototype-driven_Semantic_ICCV_2025_paper.pdf · https://arxiv.org/pdf/2507.11055.pdf |
| RCA（角色对齐 type/qty/loc） | MICCAI 2026 | https://papers.miccai.org/miccai-2026/paper/2035_paper.pdf |
| MedTSC-Net | MICCAI 2026 | https://papers.miccai.org/miccai-2026/paper/0644_paper.pdf |
| 32TokenMRISeg | MICCAI 2026 | https://papers.miccai.org/miccai-2026/paper/1432_paper.pdf |

### 3.2 错误 / 扰动 / 不一致相关（顶会或强相关）

| 文献 | 说明 | PDF |
|------|------|-----|
| ARSeg MICCAI 2025 | 缺 attribute；同 QaTa | 同上 |
| Your Left! MICCAI 2025 | 相对位置/左右 | 同上 |
| SEER MICCAI 2026 | 自由文本扰动 + grounded reasoning（3D） | https://papers.miccai.org/miccai-2026/paper/3761_paper.pdf |
| MRSeg3D MICCAI 2026 | 指令扰动基准 | https://papers.miccai.org/miccai-2026/0673-Paper0767.html |
| Prompt Group-Aware MICCAI 2026 | 等价提示一致性（病理） | https://papers.miccai.org/miccai-2026/paper/5066_paper.pdf · https://arxiv.org/html/2603.06384 |
| Extent leakage（反事实·标注泄露） | **强烈建议读**：提示词从 mask 泄露范围 | https://arxiv.org/pdf/2611.13970.pdf |
| Adv. Robustness of medical VLSM | FGSM/PGD on VL 分割（非文本语义攻击） | https://arxiv.org/html/2505.02971 |

### 3.3 小灶 / 尺寸不平衡（不必是文本引导）

| 文献 | 出处 | 要点 | PDF |
|------|------|------|-----|
| Inverse Weighting | **MICCAI 2020** | 按病灶体积反比加权，提小灶检出 | https://arxiv.org/pdf/2007.10033.pdf |
| Tiny lesion detection survey | Artif. Intell. Rev. 2024 | 肺结节等小目标检测综述 | https://link.springer.com/article/10.1007/s10462-024-10762-x |
| STS-Net | Sci. Rep. 2025 | 小目标分割框架 + 增强 | https://www.nature.com/articles/s41598-025-94437-9 |
| Inf-Net | TMI / 早期 COVID CT | 半监督感染分割经典 | https://arxiv.org/pdf/2004.14133.pdf |

### 3.4 代码仓库（对照实现）

- SGSeg: https://github.com/ShuchangYe-bib/SGSeg  
- ProLearn: https://github.com/ShuchangYe-bib/ProLearn  
- ARSeg: https://github.com/w7jie/ARSeg  
- LanGuide: https://github.com/Junelin2333/LanGuideMedSeg-MICCAI2023  
- MMI-UNet: https://github.com/nguyenpbui/MMI-UNet  
- Inverse weighting: https://github.com/neuro-ml/inverse_weighting  
- LViT 数据/代码: https://github.com/HUANGLIZI/LViT  

---

## 4. 主流工作 Limitation / 不足（可借力的「缝」）

> 下列为各文**自己承认或隐含未解决**的点，便于 related work 与 motivation 用词；引用时请回查原文 Limitation/Discussion。

### 4.1 临床可用性

- **SGSeg / ProLearn / 多数多模态**：推理仍依赖「生成文本 / 原型 / 报告语义」；**分割先于写报告**的流程下，错误生成文本会传导到 mask（SGSeg 动机即此，但未系统评估 **故意错误** 文本）。  
- **Location-Aware+SAM2 等**：仍要文本或强提示源；轻量微调不等于可无监督部署。

### 4.2 提示假设过强

- **ARSeg 自己指出的先验问题**：以往假设各属性**总是完整**；临床常缺项。  
- **ARSeg 未覆盖**：属性**错误**（写了但写反）≠ 缺失。  
- **RCA**：强化角色对齐，隐含假设训练/测试角色语义**正确**；错误 location 角色可能被对齐得「更错」。  
- **Extent leakage 文**：许多基准提示从 **GT mask 算出来**，模型可能在学「面积/肺区泄露」而非真正视觉分割——评测乐观。

### 4.3 指标与难例

- 几乎所有 QaTa 表只报 **全局 Acc/Dice/Jaccard**；不拆 **小面积 / 单侧 / 单灶**。  
- 你们已证实：全局 0.91 时 tiny 仍 ~0.61——主流工作的 limitation 叙述可写：*average Dice masks focal misses*。

### 4.4 融合与规模

- **ViTexNet 等**：强调算力，但仍在完整正确文本下刷点。  
- **半监督 TextMatch**：依赖伪标签质量；噪声提示下未充分讨论。  
- **MLLM 路线（32Token 等）**：成本高、难部署；小灶边界是否保住存疑。

### 4.5 可写成你们 Introduction 的「缺口清单」

1. 缺 **错误文本（尤其 laterality）** 的标准压力测试。  
2. 缺 **文本–预测 mask 一致性 / 拒识**。  
3. 缺 **形态分层** 下的文本增益分析（何时有用）。  
4. 小灶召回与文本引导 **脱节**（融合堆叠不解决 &lt;2% 面积漏检）。  
5. 标注衍生提示的 **extent leakage** 需在方法与评测上显式处理。

---

## 5. GAN / 对抗训练：落地注意（避免走弯路）

1. **先定义攻击面**：临床更常见的是 **语义错误文本**，不是像素 FGSM；优先 `flip_lat` / `mismatch`。  
2. **判别器输入建议** `(I, T, M_pred)` 或 `(T_embed, mask_geometry)`，输出 match 概率；分割器可加「可信门控」：`M = g·M_text + (1-g)·M_vision`。  
3. **正负样本**：正=原文本；负=flip_lat、随机配对、空文本（空文本是「缺失」不是「错误」，标签要分开）。  
4. **别一上来上大 GAN**：BCE 一致性头往往更稳；GAN 作辅助。  
5. **与 ARSeg 差异一句话**：ARSeg=缺失鲁棒；你们=**错误与不一致**鲁棒 + 拒识。

---

## 6. 与现有仓库资产的映射

| 资产 | 用途 |
|------|------|
| `scripts/analyze_hard_cases.py` · `outputs/samples/hard_cases_rich_pct100/` | 分层协议 / tiny 表 |
| `scripts/eval_slot_precision.py` · shuffle_S3 | 错误方位基线 |
| `agent_prompt/features.py` · `lung_zones.py` | 预测 mask → 槽位，做一致性检测 |
| `config/training_stage4.yaml` · `LanGuideMedSegStage4` | 小灶 / 高分辨率文本融合 |
| `config/training_crop_*.yaml` | 两阶段 crop |
| `experiments/RESULTS_TABLE.md` §9 | 已完成结果 |

---

## 7. 近期执行清单（可勾选）

- [x] **脚本**：`scripts/launch_matrix.sh` · `scripts/_common.sh` · `scripts/eval_cxas_lung_gate.py`  
- [ ] **P0 少数据 Wave1**：`gran_{notext,loc,full}_pct25` → RESULTS §11  
- [ ] **P0 Wave2 门控**：过关则 `stage4_pct25` + 赢家 `*_pct50`；否则停开提示侧 pct  
- [ ] **P1 CXAS**：门控套 `base_pct25` / `rich_pct25` / Wave1 最佳（无重训）  
- [ ] Phase B2 + Phase A  
- [ ] sized/zone/crop @pct25：仅当 loc 线有增益再开  
- [ ] GAN：靠后  

---

## 8. 解剖学先验引导（你想做的方向）

> **工具卡片 + 文献对照全文**：[`experiments/ANATOMY_GUIDED.md`](ANATOMY_GUIDED.md)（CXAS 安装/用法、缺口表、最小实验）。

### 8.1 概念澄清（写论文前先钉死）

| 概念 | 含义 | 正位 CXR（QaTa 类） | 侧位 CXR |
|------|------|---------------------|----------|
| **肺野 zones**（上/中/下野） | 按高度三等分的放射学术语 | 常用、可近似；你们 `lung_zones.py` / zone_* 已在做 | 侧位对「前后」更清晰 |
| **肺叶 lobes**（上/中/下叶） | 解剖叶裂分隔的真实结构 | **正位很难可靠分叶**（叶裂投影重叠） | 略好，仍远不如 **CT** |
| **肺炎分布先验** | 如社区获得性偏下叶、吸入性偏坠积区、病毒性可弥漫/外周等 | 可作**软约束/解释**，不宜当硬标签 | 同左 |

QaTa 文本写的是 *upper/middle/lower left lung*（**肺野**），不是严格 lobectomy 意义上的 lobar anatomy。你们 zone 实验 Dice 未超 original，说明**只改提示措辞不够**；更有戏的是把解剖变成 **可检验的空间约束 + 可解释输出**。

### 8.2 首选工具：CXAS（整理）

| 项 | 内容 |
|----|------|
| 仓库 | https://github.com/ConstantinSeibold/ChestXRayAnatomySegmentation |
| 权重 | https://huggingface.co/cmseibold/cxas-models |
| PDF | https://arxiv.org/pdf/2306.03934.pdf · BMVC https://bmvc2022.mpi-inf.mpg.de/0058.pdf |
| 推荐模型 | `M2F_anatomy_v2`（正位+侧位、更锐） |
| 本仓用法 | 离线出肺/zone → `M_pred ∩ M_lung` + occupancy vs 文本（见 ANATOMY_GUIDED §1） |
| 备选 | CheXmask（只要肺轮廓）；`lung_zones.py`（几何对照） |

### 8.3 相关工作：这个子方向有没有「解剖学引导」？

**结论（QaTa 文本引导感染分割）**：主流把解剖压成 **自然语言 / 向量槽**（LanGuide、C2FVL 的 8 维 zone 向量、SGSeg 的 location 词、RCA 角色、CGSM 概念 token）；**几乎没有人**用 CXAS/CheXmask 像素解剖做 **感染门控或文本–结构一致性**。

| 类型 | 代表 | 和你们的关系 |
|------|------|--------------|
| 同赛道·仅文本解剖 | LanGuide / TGCAM / MMI / SGSeg / RCA | 要对齐；他们无显式解剖 mask |
| 同赛道·软 zone 向量 | C2FVL | 最接近「结构先验」，但仍非像素解剖 |
| CXAS 用于造数据 | MIMIC-ILS ([arXiv:2511.15186](https://arxiv.org/abs/2511.15186)) | 用 CXAS 生成病灶标注；**非**推理门控/拒识 |
| 分类 / XAI 肺约束 | ASCE-XAI、anatomic boundary-aware | 分类解释，非文本引导 Dice |
| 解剖 VL | CheXanatomy MICCAI 2026 | 报告/VLM，非感染分割 |
| 解剖本身 | CF-Seg、CheXmask、CXAS | 工具/教师，不是竞争对手任务 |

**可写的缝**：结构侧解剖 × 语言引导感染分割 ×（可选）错误文本拒识——与「又刷一个 QaTa Dice」和「又做一个肺分割」都错开。

### 8.4 三条技术路线（由易到难）

**R1. 解剖掩膜门控（优先，CXAS）** — `M_inf = M_pred ∩ M_lung`；zone occupancy ↔ 文本 → Phase B。  
**R2. 多任务感染 + 解剖/zone 头** — 可解释 heatmap。  
**R3. 肺炎分布软先验** — 可消融；COVID≠普通细菌性肺炎。

侧位：CXAS 已支持；作扩展 case study。真五叶仍看 CT（LobePrior）。

### 8.5 和现有实验的关系

- `zone_*` 提示侧弱 → 转 **结构侧**（本线）。  
- 错误文本：CXAS occupancy = 看图校验器。  
- 小灶：门控减肺外假阳；召回仍靠 stage4 / crop / inverse weighting。

### 8.6 建议最小实验

见 [`ANATOMY_GUIDED.md` §3](ANATOMY_GUIDED.md)：QaTa test 出 CXAS → 门控 rich/base → occupancy vs flip_lat AUROC。

---

## 9. 备注

- MICCAI open access 根目录：https://papers.miccai.org/  
- 若链接 404，用同页 HTML 或 arXiv 号检索 PDF。  
- 本文不替代 `PENDING_RUNS.md` 的机房跑法；跑法细节仍以 PENDING / CONTINUE 为准。
