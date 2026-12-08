# 文本引导分割 × SAM / DINO 文献整理

> 配合 `LITERATURE.md`（QaTa / LanGuide 主线）使用。  
> 本文件收录：**文本如何接到 SAM/SAM2**、以及 **DINO / Grounding DINO** 背景。  
> 便于后续精读；数字以各文原表为准，引用前请回查原文。

---

## 0. 读前地图

### 0.1 共同问题

SAM 原生强项是 **点 / 框 / 粗 mask**，不擅长直接理解自然语言。  
几乎所有「文本 + SAM」工作都在做：

> **文本 →（翻译成）点 / 框 / 粗 mask / embedding → SAM 出精细 mask**

### 0.2 三条技术路线（精读时按类看）

| 路线 | 文本变成什么 | 代表 |
|------|--------------|------|
| A. 检测/显著图再分割 | 框或热力图→框 | Grounded SAM, MedCLIP-SAM, LuGSAM |
| B. 多提示再分割 | 点 ± 粗 mask ± 文本向量 | Prompt-RIS, PPT, Location-Aware |
| C. 融合向量 / 注入编码器 | embedding 或调制图像特征 | EVF-SAM, LGA, OpenWorldSAM |
| D. LLM/Agent 出空间提示 | 离散坐标点/框 | SAM4MLLM（与你们 agent 叙事近） |
| E. 统一多提示模型 | 原生 text+视觉 prompt | SEEM |

### 0.3 建议精读顺序（结合你们工作）

1. **必读（同设定 / 可对标）**：Location-Aware + MedSAM2；LGA  
2. **范式必读（通用顶会）**：EVF-SAM；Prompt-RIS；Grounding DINO + Grounded SAM  
3. **和 agent 叙事近**：SAM4MLLM；PPT（负点 / 噪声问题）  
4. **选读**：HybridGL；OpenWorldSAM；MedCLIP-SAMv2；SEEM；TGSAM-2  
5. **背景**：SAM 原文 §text-to-mask；DINO（检测）

---

## 1. CLIP 为什么「噪声大、爱盯局部」

> PPT（CVPR 2024）等文常提：直接用 CLIP 引导 SAM 收益有限，甚至变差。根因如下。

### 1.1 CLIP 在学什么

CLIP 用 **整图 ↔ 整句** 对比学习：一张图和一个 caption 拉近，和其他 caption 推远。  
监督是 **图像级** 的，没有像素/框标注。

因此：
- 它很会做「这张图和这句话是否匹配」；
- 它 **不会** 自然学会「这句话对应哪些像素」。

后人用 GradCAM / ScoreCAM / 相似度图等，把 CLIP 的匹配 **反推成热力图**，当作伪定位——这一步本身就是近似，所以 **热力图粗糙、抖动、常漏边**，即「噪声大」。

### 1.2 为什么爱盯「局部」

分类/检索最优策略往往是抓住 **最有辨识度的部位**，而不是完整物体轮廓：
- 认鸟 → 盯喙或头部即可；
- 认车 → 盯车轮或车标即可；
- 认「感染」类描述 → 可能只亮最显眼的一小片影，而不是整片受累区。

这对 **分类** 够用，对 **分割** 不够：热力图只盖住物体一部分 → 转成点/框后：
- 正点落在局部 → SAM 可能只切出一块；
- 框偏小/偏歪 → mask 跟着错；
- 背景也有高响应 → 假阳性点。

### 1.3 对「接 SAM」意味着什么

| 现象 | 接到 SAM 后的后果 |
|------|-------------------|
| 热力图糊、越界 | 框/点不准，mask 粘连背景 |
| 只亮局部 | 欠分割；漏掉完整目标 |
| 多实例/方位句难消歧 | 切错对象 |

所以 PPT 要用 **正/负点 + 课程学习**；Prompt-RIS / Location-Aware 要 **多类 prompt + 可学习融合**；EVF-SAM 要 **看图再编码文本（early fusion）**——都是在补 CLIP「图像级、偏局部」的坑。

### 1.4 和你们任务的对应

QaTa 三句里的 **方位槽** 恰恰是在约束「不要只盯某处高亮」：  
文本已说 upper left，模型就不该只响应最亮的右下斑片。  
Location-Aware 的六区位置损失、你们的 location 条件，和「压 CLIP 局部偏置」是同一类动机。

---

## 2. DINO 族（背景，读 Grounded SAM 前先看）

> 注意：与自监督 **DINO（self-distillation）** 同名不同物。此处是 **检测 DINO**。

### 2.1 DINO（检测，2022）

- 全称：DETR with Improved deNoising anchOr boxes  
- 基座：DETR 式 object query 端到端检测  
- 核心思想：
  1. Query 带 **动态 4D 锚框**，层层 refinement  
  2. **对比去噪**：对真值框加噪 → 近邻正样本要重建框，稍远负样本要预测「无物体」  
  3. **混合 query 选择**：用 encoder 高响应位置初始化锚框  
- 一句话：更好训、更稳的 DETR 检测器。

### 2.2 Grounding DINO（2023）

- 论文：*Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection*  
- 链接：https://arxiv.org/abs/2303.05499  
- 代码：https://github.com/IDEA-Research/GroundingDINO  
- 思想：在 DINO 上接语言，做 **开放词汇检测 / 指代框选**  
- 结构要点：
  1. 图像 encoder（Swin）+ 文本 encoder（BERT）  
  2. 图文交叉注意力特征增强  
  3. **语言引导 query 选择**（按文–图相似度挑 ~900 query）  
  4. 跨模态 decoder → 输出 **框 + 短语**  
- 输入示例：`"a cat. a dog."`（类别间用句号分隔）  
- 输出：对应框；**不输出精细 mask**（mask 交给 SAM）

### 2.3 Grounded SAM

- 流水线：`文本 → Grounding DINO(框) → SAM(mask)`  
- 工程入口（社区常用）：IDEA-Research / IDEA 系 Grounded-Segment-Anything  
- 优点：开放世界、好用；缺点：框错则 mask 错；医学域常需适配

---

## 3. 论文卡片（详细）

### 3.1 SAM 原文中的 text-to-mask

| 项 | 内容 |
|----|------|
| 出处 | Kirillov et al., **ICCV 2023** |
| 链接 | https://arxiv.org/abs/2304.02643 |
| 做法 | 训练用 CLIP **图像**嵌入作 prompt；推理换 CLIP **文本**嵌入（靠 CLIP 对齐偷渡） |
| 结论 | 概念可行；复杂指代表达弱 → 后续工作专门强化「文本→prompt」 |
| 精读 | §6.2 Zero-Shot Text-to-Mask |

---

### 3.2 Prompt-RIS

| 项 | 内容 |
|----|------|
| 出处 | Shang et al., **CVPR 2024** |
| 链接 | https://openaccess.thecvf.com/content/CVPR2024/html/Shang_Prompt-Driven_Referring_Image_Segmentation_with_Instance_Contrasting_CVPR_2024_paper.html |
| 任务 | Referring Image Segmentation（自然语言指代分割） |
| 做法 | Prompt-tuning CLIP（双向 cross-modal prompting）→ 生成 mask/点/文本提示 → SAM；+ 实例对比学习 |
| 要点 | 端到端桥接 CLIP↔SAM；多提示而非单一热力图 |
| 与你们 | 流程像 Location-Aware；域是自然图像 RIS |

---

### 3.3 PPT（Point PrompTing）

| 项 | 内容 |
|----|------|
| 出处 | Dai & Yang, **CVPR 2024** |
| 链接 | https://openaccess.thecvf.com/content/CVPR2024/html/Dai_Curriculum_Point_Prompting_for_Weakly-Supervised_Referring_Image_Segmentation_CVPR_2024_paper.html |
| 任务 | 弱监督 RIS + 借用 SAM |
| 做法 | CLIP 对齐 → **正/负点** 生成器 → SAM；**课程学习**（先简单物体图再复杂 RIS） |
| 要点 | 直接接 SAM 会因 CLIP 噪声与局部聚焦而退化；负点用来「明确不要切哪」 |
| 与你们 | 解释「为何不能裸用 CLIP 热力图」；负点/课程可借鉴 |

---

### 3.4 HybridGL

| 项 | 内容 |
|----|------|
| 出处 | Liu et al., **CVPR 2025** |
| 链接 | https://openaccess.thecvf.com/content/CVPR2025/html/Liu_Hybrid_Global-Local_Representation_with_Augmented_Spatial_Guidance_for_Zero-Shot_Referring_CVPR_2025_paper.html |
| 代码 | https://github.com/fhgyuanshen/HybridGL |
| 任务 | **零样本、免训练** RIS |
| 做法 | SAM 出候选 mask → CLIP 混合全局/局部特征打分 → **空间先验**（位置/关系/一致性）加权选 mask |
| 要点 | 文本不直接驱分割头，只负责「挑选」SAM 提案 |
| 与你们 | 训练-free 基线思路；空间先验与方位槽同族 |

---

### 3.5 EVF-SAM

| 项 | 内容 |
|----|------|
| 出处 | 社区强基线；arXiv:2406.20076 |
| 链接 | https://arxiv.org/abs/2406.20076 |
| 代码 | https://github.com/hustvl/EVF-SAM |
| 任务 | 文本提示的 referring segmentation（RefCOCO/+/g） |
| 做法 | **Early-fusion** 多模态编码器（如 BEIT-3）同时吃图+文 → 得到 referring embedding → 作 SAM prompt |
| 要点 | 纯 CLIP 文本 prompt 弱（文未见过当前图）；early fusion 显著强于 late fusion |
| 与你们 | 「报告条件分割」若接 SAM，优先参考此融合方式 |

---

### 3.6 SAM4MLLM

| 项 | 内容 |
|----|------|
| 出处 | Chen et al., **ECCV 2024** |
| 链接 | https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/10570.pdf |
| 任务 | MLLM + 指代分割 |
| 做法 | MLLM 输出 **离散框/点**（含正负）；再交 SAM 出 mask；可用「主动询问点是否在目标上」 |
| 要点 | 不强迫 LLM 直接出像素；语言只负责空间提示 |
| 与你们 | **与 agent 生成/修正提示最同构**：agent→空间/文本提示→分割器 |

---

### 3.7 OpenWorldSAM

| 项 | 内容 |
|----|------|
| 出处 | **NeurIPS 2025** |
| 链接 | https://proceedings.neurips.cc/paper_files/paper/2025/hash/32fa3ddb3a6350cd1ab68e25f1c59982-Abstract-Conference.html |
| 代码 | https://github.com/GinnyXiao/OpenWorldSAM |
| 任务 | 开放词汇语义/实例/全景；扩展 **SAM2** |
| 做法 | 冻 SAM2+VLM，轻量适配（约 4.5M）；类别句/句子提示；**positional tie-breaker** 区分多实例 |
| 与你们 | SAM2+语言、参数高效；多病灶实例可参考 tie-breaker |

---

### 3.8 SEEM

| 项 | 内容 |
|----|------|
| 出处 | Zou et al., **ICCV 2023** |
| 链接 | https://arxiv.org/abs/2304.06718 |
| 代码 | https://github.com/UX-Decoder/Segment-Everything-Everywhere-All-At-Once |
| 任务 | 统一提示分割接口 |
| 做法 | 点/框/涂鸦/mask/**文本**/跨图区域 → 联合视觉–语义空间解码；可组合提示 |
| 要点 | 不是「SAM+外挂」，而是原生多提示统一模型 |
| 与你们 | Related work 里「通用提示分割」代表；非 QaTa 主对照 |

---

### 3.9 Location-Aware Parameter Fine-Tuning + MedSAM2

| 项 | 内容 |
|----|------|
| 出处 | Gao et al., **MICCAI 2025** |
| 链接 | https://papers.miccai.org/miccai-2025/0507-Paper2608.html ；PDF: https://papers.miccai.org/miccai-2025/paper/2608_paper.pdf |
| 任务 | **QaTa-COV19 + MosMedData+** 多模态肺感染分割（与你们同设定） |
| 做法 | CXR-CLIP + QGAF 融合 → 粗 mask / 点 / 文本 prompt → **MedSAM2**；+ 六区位置分类损失；轻量微调（约 16.9M） |
| 常引结果 | QaTa Dice **≈92.06%**，mIoU **≈84.89%** |
| 与你们 | **公开近高点**；方位损失与三槽 location 对齐；P1 精读 |

---

### 3.10 LGA（Language Guide Adapter）

| 项 | 内容 |
|----|------|
| 出处 | **MICCAI 2024** |
| 链接 | https://papers.miccai.org/miccai-2024/459-Paper3350.html ；PDF: https://papers.miccai.org/miccai-2024/paper/3350_paper.pdf |
| 代码 | https://github.com/JiHooooo/LGA |
| 任务 | 同 QaTa / MosMed + 报告文本 |
| 做法 | BERT 报告嵌入 + **Adapter/FFM** 注入 SAM 图像编码器；大部分权重冻结 |
| 与你们 | 同基准的「SAM+语言适配器」对照；参数高效 |

---

### 3.11 MedCLIP-SAM / MedCLIP-SAMv2

| 项 | 内容 |
|----|------|
| 出处 | Koleilat et al., MICCAI 2024；v2 arXiv:2409.19483 |
| 链接 | https://arxiv.org/abs/2403.20253 ；v2 https://arxiv.org/abs/2409.19483 |
| 主页/代码 | https://tahakoleilat.github.io/MedCLIP-SAM/ ；https://github.com/HealthX-Lab/MedCLIP-SAM |
| 任务 | 通用医学文本驱动分割（超声/MRI/X-ray/CT 等） |
| 做法 | 微调 BiomedCLIP → 显著图（gScoreCAM 等）→ CRF/后处理 → **框** → SAM；可弱监督再训 |
| 与你们 | 零样本/弱监督范式；非 QaTa 三句模板专用 SOTA 表 |

---

### 3.12 LuGSAM

| 项 | 内容 |
|----|------|
| 出处 | Multimedia Tools and Applications, 2025 |
| 链接 | https://link.springer.com/article/10.1007/s11042-025-21094-5 |
| 任务 | ICU 胸片 **肺区** 分割（器官级，非感染灶） |
| 做法 | 文本（如 “right lobe”）→ Grounding DINO 框 → SAM；迭代调框 |
| 与你们 | 同模态（CXR）+ Grounded SAM 管线；任务粒度不同，勿与 QaTa 感染 Dice 混比 |

---

### 3.13 TGSAM-2

| 项 | 内容 |
|----|------|
| 出处 | **MICCAI 2025** |
| 链接 | https://papers.miccai.org/miccai-2025/0921-Paper0846.html |
| 任务 | 医学序列/体积上的文本引导 SAM-2 |
| 做法 | 文本条件化视觉感知；改 memory encoder，使跟踪结合医学文本 |
| 与你们 | SAM2+文本医学向；数据形态是序列/3D，非单张 QaTa 主线 |

---

### 3.14 SAM-PTx（选读）

| 项 | 内容 |
|----|------|
| 出处 | arXiv:2508.00213 |
| 链接 | https://arxiv.org/abs/2508.00213 |
| 做法 | 冻 CLIP 文本；Parallel-Text adapter 注入 SAM 图像编码器 MLP 旁路 |
| 与你们 | 参数高效「文本语义注入」参考 |

---

## 4. 与主线文献的关系（指针）

主线（LanGuide / SGSeg / TGCAM / MMI-UNet 等）见：`LITERATURE.md`。

| 你们当前 | 本文件中的近邻 |
|----------|----------------|
| GuideDecoder 吃三槽文本 | LGA / EVF-SAM（文本如何进视觉） |
| Agent 起草/修正提示 | SAM4MLLM（语言→空间提示）；SGSeg（无外部报告推理，在 LITERATURE） |
| 方位先验 | Location-Aware 位置损失；PPT/HybridGL 空间线索 |
| 对标公开 SOTA | Location-Aware ≈92% Dice（QaTa） |

差异化一句话可维持：  
**在已有 LanGuide 上，用可自修正的提示生成缩小「无可靠报告」与「GT 文本」缺口；SAM 线是可选后端/对照，不是必须换基座。**

---

## 5. 速查表（出处 + 一句话）

| 短名 | 出处 | 一句话 |
|------|------|--------|
| SAM text-to-mask | ICCV 2023 | CLIP 嵌入偷渡文本 prompt，概念验证 |
| DINO | 检测 2022 | DETR + 对比去噪锚框 |
| Grounding DINO | 2023 | DINO + 语言 → 开放词汇框 |
| Grounded SAM | 工程组合 | 文→框→SAM mask |
| Prompt-RIS | CVPR 2024 | CLIP prompt-tune → 多提示 → SAM |
| PPT | CVPR 2024 | 正负点 + 课程；点明 CLIP 噪声/局部问题 |
| HybridGL | CVPR 2025 | 免训练：SAM 提案 + CLIP/空间打分 |
| EVF-SAM | arXiv 2024 | Early fusion 多模态向量提示 SAM |
| SAM4MLLM | ECCV 2024 | MLLM 出点/框再 SAM |
| OpenWorldSAM | NeurIPS 2025 | SAM2 + 语言，轻量开放词汇 |
| SEEM | ICCV 2023 | 统一多提示分割（含文本） |
| Location-Aware | MICCAI 2025 | QaTa 报告→多提示→MedSAM2，≈92% |
| LGA | MICCAI 2024 | 报告 Adapter 注入 SAM，QaTa 同设定 |
| MedCLIP-SAM(v2) | MICCAI/arXiv | 医学 CLIP 显著图→框→SAM |
| LuGSAM | MTA 2025 | ICU CXR 肺区 Grounded SAM |
| TGSAM-2 | MICCAI 2025 | 文本条件 SAM2（序列/3D） |

---

## 6. 精读检查清单（每篇可过一遍）

- [ ] 文本输入形态：自由句 / 类别名 / 报告模板 / MLLM 对话？  
- [ ] 接到 SAM 的信号：点 / 框 / mask / embedding / 注入特征？  
- [ ] SAM 权重：冻全模 / 只训 decoder / adapter / MedSAM2？  
- [ ] 是否处理 CLIP 局部偏置或噪声（负点、位置损失、early fusion…）？  
- [ ] 与 QaTa 是否同设定？数字能否进你们 related work 表？  
- [ ] 与 agent 线：提示是外部给定，还是可自生成/自修正？
