# 可参考文献整理（QaTa / 文本引导肺感染分割）

> 配合 `CONTINUE.md` 使用。条目来自你提供的书目；两篇 Chen IJCV 条目为同一文，已去重。  
> 数字多为论文 Table 原报（%）或小数；不同论文预处理/实现可能略有差异，引用时请回查原文。  
> **文本×SAM / DINO 扩线**：见同目录 [`SAM_TEXT_GUIDED.md`](./SAM_TEXT_GUIDED.md)（含 CLIP 噪声说明、精读顺序与论文卡片）。

---

## 1. 文献一览（按对你工作的相关度）

| # | 文献 | 类型 | 与你的关系 |
|---|------|------|------------|
| 1 | **Zhong et al.** Ariadne’s Thread / LanGuideMedSeg（MICCAI 2023） | 你的基线方法 | 仓库本体；QaTa 三句提示 + GuideDecoder |
| 2 | **Ye et al.** SGSeg（MICCAI 2024） | 强相关 | **训练用文本、推理无文本**；直接对接你们的 no-text / agent 生成提示线 |
| 3 | **Guo et al.** TGCAM（MICCAI 2024） | 强相关 | 同数据同任务：Common Attention + 迭代文本增强；解码端图文交互参考 |
| 4 | **Bui et al.** MMI-UNet（MICCAI 2024）* | 强相关对照 | 编码端 Image-Text Matching；QaTa 常用强基线（你列表未列全，社区常一起比） |
| 5 | **Chen et al.** Medical V&L Survey（IJCV 2026） | 综述框架 | 任务分类、融合架构、数据集与挑战；写 related work / 定位用 |
| 6 | **Li et al.** VLM in medical image analysis（Inf. Fusion 2025） | 综述框架 | 从简单融合→大模型；分割/提示/少样本叙述可引用 |
| 7 | **Müller et al.** Robust chest CT COVID segmentation（IMU 2021） | 弱相关背景 | **纯视觉、CT、有限数据**；非文本引导，作模态/数据稀缺背景即可 |
| 8 | Google Scholar「cites Ariadne’s Thread」 | 引用链入口 | 用来扫跟进工作，不是单篇论文 |

\*MMI-UNet 常与 TGCAM / LanGuide 同表对比；建议补进 related work。

---

## 2. 各文要点

### 2.1 Zhong / Ariadne’s Thread（LanGuideMedSeg）— 你的方法
- **设定**：CXR 感染区分割；文本为性质 / 数量 / 方位三槽模板（非自由报告）。
- **结构**：CXR-BERT + ConvNeXt + GuideDecoder 交叉注意力。
- **论文常引 QaTa Dice**：约 **89.78%**（mIoU≈81.45%）；你们本机复现 `gt_text`≈**0.839**（见下，实现/权重差异正常）。
- **对你**：一切实验的对照锚点；agent 环是在「推理时文本从哪来」上延伸。

### 2.2 Ye et al. — SGSeg（MICCAI 2024）⭐ 最值得跟
- **问题**：语言引导分割在推理时仍要报告 → 临床决策支持用不了。
- **做法**：训练用 GT 文本；推理用 **LERG** 自生成报告做 self-guidance（目标检测 + 位置注意力 + 弱监督伪标签）。
- **QaTa（推理无外部文本）**：Dice **0.874** / Jaccard **0.778**；仍低于当时多模态上界 LanGuideSeg **0.898**。
- **对你**：叙事几乎同构——你们用 **agent draft/refine** 代替外部文本；可对标「无外部文本推理」协议，并强调方位先验（与论文 localization 动机一致）。代码：[SGSeg](https://github.com/ShuchangYe-bib/SGSeg)。

### 2.3 Guo et al. — TGCAM（MICCAI 2024）
- **问题**：常规 cross-attn 主从关系导致文本信息在层间流失。
- **做法**：**Common Attention**（解码期对等图文交互）+ **Iterative Text Enhancement**。
- **数据**：QaTa-COV19 + MosMedData（LViT 风格三句标注）。
- **QaTa 常引**：Dice **≈90.60%** / mIoU **≈82.81%**。
- **对你**：解码融合可参考；若继续改 GuideDecoder，可作同任务强对照。代码：[TGCAM](https://github.com/G-peppa/TGCAM)。

### 2.4 Chen et al. — MVLM Survey（IJCV 2026）
- 覆盖：报告生成、VQA、**文本引导分割**、诊断预后、图文检索等。
- 贡献：跨任务看融合策略、数据集与指标、挑战与趋势；附论文/代码合集。
- **对你**：Related Work 总骨架；把 LanGuide / agent 提示放进 “text-guided MIS + inference without report” 子问题。合集：[GitHub](https://github.com/YtongXie/Medical-Vision-and-Language-Tasks-and-Methodologies-A-Survey)。

### 2.5 Li et al. — VLM Survey（Information Fusion 2025）
- 线索：简单融合 → 零/少样本 → 医学通用大模型；含分类、分割、报告、VQA、生成等。
- **对你**：写「提示/适配器/少样本」动机时引用；不必当主对照实验。仓库：[XiangQA-Q/VLM-in-MIA](https://github.com/XiangQA-Q/VLM-in-MIA)。

### 2.6 Müller et al. — CT COVID 有限数据分割（2021）
- 2.5D / 集成、有限标注下的 CT 肺感染分割；**无语言模态**。
- **对你**：仅作「感染分割困难 + 数据稀缺」背景；主线是 CXR+文本，勿与 QaTa 文本引导表混比。

### 2.7 Scholar「citing Ariadne’s Thread」
- 用来追踪谁在 QaTa 上超过 / 扩展 LanGuide（如 LViT 文本、MMI-UNet、Location-Aware+SAM2、SGSeg/ProLearn 等）。

---

## 3. 对你研究的「有用工作」优先级

| 优先级 | 工作 | 可迁移点 |
|--------|------|----------|
| P0 | **SGSeg** | 无外部文本推理协议；自生成文本 vs 你们 agent；方位/定位监督 |
| P0 | **LanGuide 自身消融** | 方位主导、低数据、w/o text 下界（你们已有实验叙事） |
| P1 | **TGCAM / MMI-UNet** | 同基准 SOTA 表；编码器 vs 解码器融合对照 |
| P1 | **Location-Aware + SAM2（MICCAI 2025）** | 报告→粗 mask/点/文本 + 位置损失；轻量微调；QaTa≈**92.06%**（社区近高点之一） |
| P2 | 两篇综述 | 写作与任务定位 |
| P3 | Müller 2021 | 背景一句即可 |

你们当前 agent 线的差异化一句话：  
**在冻结/已有 LanGuide 上，用可自修正的三槽提示生成，缩小「无可靠报告」与「GT 文本上界」的 Dice 缺口**（现约 0.12）。

---

## 4. QaTa-COV19 上「目前最好」怎么说

### 4.1 公开文献（完整多模态，test 上 GT/配套文本）

社区同设定下常见阶梯（Dice ↑，摘自各文 Table，便于写 related work）：

| 方法 | 出处 | QaTa Dice（约） | 备注 |
|------|------|----------------:|------|
| LViT | TMI / 奠基文本标注 | 83.7% | 文本基准提供方 |
| LanGuideSeg / Ariadne | MICCAI 2023 | **89.8%** | 你的方法论文数 |
| TGCAM | MICCAI 2024 | **90.6%** | Common Attention |
| MMI-UNet | MICCAI 2024 | **90.9%** | 编码端匹配 |
| Location-Aware + SAM2 | MICCAI 2025 | **≈92.1%** | 轻量微调；多文表中居前 |
| 更新 2025–26 方法（RCA / SSA 等） | MICCAI/arXiv | **≈91.5–92+%** | 持续上涨；引用时核原文 |

**结论（公开 SOTA）**：写「目前最好」宜表述为 **约 92% Dice 量级（MICCAI 2025 Location-Aware 等）**，并注明仍在快速刷新；不要只报 2023 的 89.8%。

**无外部文本推理**的单独赛道：SGSeg **87.4%**，低于全多模态上界，但这才是和你们 agent 设定更可比的一档。

### 4.2 你们仓库里的实测（同一 ckpt，QaTa test n=2113）

| 条件 | Dice | IoU |
|------|-----:|----:|
| empty_generic | 0.497 | 0.361 |
| bad_init | 0.437 | 0.303 |
| agent_draft | 0.667 | 0.537 |
| **agent_refined** | **0.719** | **0.607** |
| **gt_text（本机上界）** | **0.839** | **0.753** |

- 本机 **最好仍是 gt_text ≈ 0.839**，低于论文 0.898，对比文献时用「相对本机上界」更诚实。  
- Agent 最好：**refined 0.719**（距本机 gt 还差 ~0.12；距公开 SOTA ~0.20）。

---

## 5. 写作时建议怎么引用你这份书单

1. **综述开篇**：Chen IJCV + Li InfFusion → 医疗 V&L / 文本引导分割版图。  
2. **任务与基线**：Zhong Ariadne + LViT 文本设定。  
3. **同数据强方法**：TGCAM、MMI-UNet、（补）Location-Aware。  
4. **问题动机（推理无报告）**：SGSeg；再落到你们的 agent self-refine。  
5. **CT/有限数据一句**：Müller；避免喧宾夺主。

---

## 6. 建议补读（未在你列表但写 QaTa 几乎必提）

- LViT（文本标注来源）  
- MMI-UNet（MICCAI 2024）  
- Location-Aware Parameter Fine-Tuning（MICCAI 2025）  
- ProLearn / textual reliance（若讲依赖与泄漏）

---

## 7. 解剖学引导（子方向速查）

> 详表与 CXAS 工具卡片：`experiments/ANATOMY_GUIDED.md`。

| 文献/工具 | 与「解剖引导感染分割」的关系 |
|-----------|------------------------------|
| **CXAS**（Seibold et al.） | **首选解剖教师**；正位+侧位+zones；https://arxiv.org/pdf/2306.03934.pdf |
| CheXmask | 大规模肺/心 anatomy mask；门控备选 |
| C2FVL | QaTa 上最接近「zone 先验」——仍是 8 维文本向量，非像素解剖 |
| MIMIC-ILS | **用过 CXAS**，但是造病灶数据，不是推理门控 |
| CheXanatomy / ASCE-XAI | 解剖进 VL / 分类解释；设定不同 |
| LanGuide→RCA 一串 | **仅文本里的 location**，无显式解剖 mask |

**缺口一句话**：QaTa 文本引导线上，显式解剖 mask × 感染门控/文本一致性仍少人做。
