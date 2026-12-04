# 解剖学引导线：CXAS 工具 + 相关工作缺口

> 更新：2026-12-04 · **状态：P1（少数据 P0 之后；不占训时）**  
> 主线定位：在 **文本引导感染分割（QaTa / LanGuide）** 上，用 **显式解剖结构**（肺/肺野 mask）做门控、一致性校验与可解释输出——不是再改一版 zone 文案。  
> 总规划见 `FOLLOWON_RESEARCH_PLAN.md`（§0 / §1 / §8）；本文件是 **工具卡片 + 文献对照**。  
> 执行顺序：先跑完 **gran_*_pct25 Wave1**；本线用 `scripts/eval_cxas_lung_gate.py` 套 `*_pct25` ckpt（∩lung）；**先于** GAN；解剖相关重训排在少数据训评之后。  
> **少数据**：门控无重训，可直接套 `base_pct25` / `rich_pct25` / Wave1 最佳预测。

---

## 1. 首选工具：CXAS（Chest X-Ray Anatomy Segmentation）

### 1.1 为什么选它

| 点 | 说明 |
|----|------|
| 覆盖 | 正位 + **侧位**；肺、肺野 zones、心、骨等最多 ~187 类 |
| 粒度 | 直接有 **lung zones**（上/中/下野等），对齐 QaTa 文本里的 upper/middle/lower |
| 用法 | 离线出解剖 mask → 门控感染预测 / 算 zone occupancy；不必先改 LanGuide |
| 可解释 | 可输出「感染落在哪些解剖区」给临床看 |

**论文 / 代码**

| 资源 | 链接 |
|------|------|
| 代码 | https://github.com/ConstantinSeibold/ChestXRayAnatomySegmentation |
| 权重 | https://huggingface.co/cmseibold/cxas-models |
| 方法文（细粒度解剖） | https://arxiv.org/pdf/2306.03934.pdf |
| BMVC 2022（CT 投影标注） | https://bmvc2022.mpi-inf.mpg.de/0058.pdf |
| TorchXRayVision 封装 | https://mlmed.org/torchxrayvision/models.html |

**推荐模型**：新工作用 `M2F_anatomy_v2`（更锐、支持侧位）；旧脚本兼容可留 `UNet_ResNet50_default`。

### 1.2 安装与最小用法（备忘）

```bash
# 按官方 README；常见：
pip install cxas   # 或 git clone + editable install
# 权重会从 HuggingFace 拉取 cmseibold/cxas-models
```

```python
# 伪代码：对单张正位 CXR 取左右肺 + zone
from cxas import ...  # 以当前包 API 为准

pred = model(image_path)          # 或 numpy / DICOM
lung = pred["left_lung"] | pred["right_lung"]
zones = {k: pred[k] for k in zone_keys}  # upper/middle/base 等类名见 docs/available_classes.md

# 门控感染预测
m_inf = (m_pred > 0.5) & (lung > 0)

# zone 占用 vs 文本 location → 一致性分数
occ = {z: (m_inf & zones[z]).sum() / max(m_inf.sum(), 1) for z in zones}
```

类名以仓库 `docs/available_classes.md` 为准；侧位有独立类集，注意官方提到的个别 zone 左右/上下命名适配。

### 1.3 在本仓库的落点（建议产出）

| 步骤 | 产出 | 用途 |
|------|------|------|
| A. 对 QaTa Test 跑 CXAS | `outputs/anatomy/qata_test/{stem}_lung.png` + zone npy/json | 一次算完可复用 |
| B. 门控 `rich_pct100` / `base` 预测 | 全局 + tiny Dice 前后对比 | 验证肺外假阳是否降 |
| C. 感染 ∩ zone → occupancy | 与文本 laterality/zone 比对 | 接 Phase B 不一致/拒识 |
| D.（可选）侧位子集 case study | 图示前后+上下 | 扩展故事，不挡 QaTa 主线 |

**注意**：CheXmask 的 lung 是 **anatomy 策略**（含实变区），适合当「肺轮廓」门控；不要用 air-cavity 式肺 mask，否则会把感染区裁掉。

### 1.4 备选工具

| 工具 | 何时用 | 链接 |
|------|--------|------|
| **CheXmask** | 只要左右肺/心、大规模多中心；无细 zone | https://physionet.org/content/chexmask-cxr-segmentation-data/ · PDF https://arxiv.org/pdf/2307.03293.pdf |
| **CF-Seg**（MICCAI 2025） | 疾病干扰下解剖更稳；可当更强解剖教师 | https://papers.miccai.org/miccai-2025/paper/4597_paper.pdf |
| **LobePrior** | **CT** 真叶裂；勿当 CXR 五叶方案 | https://github.com/MICLab-Unicamp/LobePrior |
| 本仓 `agent_prompt/lung_zones.py` | 几何三等分肺野（无学习解剖） | 已有；可作 CXAS 对照基线 |

---

## 2. 这个子方向有没有人做「解剖学引导」？

### 2.1 一句话结论

- **文本引导感染分割（QaTa 主赛道）**：**几乎没人**把 CXAS/CheXmask 这类 **显式解剖 mask** 接到感染 decoder 上做门控或文本–结构一致性；主流只把 location 写进 **自然语言 / 向量槽**。  
- **邻近领域**（分类、XAI、数据集构建、解剖本身）：解剖用得很多——别和他们撞成「又做了一个肺分割」。

### 2.2 同赛道（文本引导 · QaTa 感染分割）：解剖用到什么程度

| 工作 | 解剖怎么出现 | 有没有显式肺/zone mask |
|------|--------------|------------------------|
| LanGuide / Ariadne | 文本三槽含 upper/middle/lower | 否（纯语言） |
| LViT / MMI-UNet / TGCAM | 同上 | 否 |
| SGSeg | 强调 location 词；自生成报告 | 否（检测/注意力，非 CXAS） |
| C2FVL | 8 维向量编码 bilateral / count / L-R zones | **软特征加权**，非解剖 mask |
| RCA | type/qty/loc 角色对齐 | 否 |
| CGSM | LLM 临床概念（含分布/zone 描述） | 概念 token，非像素解剖 |
| 你们 `zone_*` | 提示侧改写成肺野/皮带用语 | 否；且 Dice 未超 original |

→ **缺口**：结构侧解剖（mask ∩ 感染、zone occupancy ↔ 文本）在 QaTa 文本引导线上仍空。

### 2.3 近邻但设定不同（写 related work 时要划清）

| 工作 | 做了什么 | 与你们的差异 |
|------|----------|--------------|
| **MIMIC-ILS**（指令病灶分割，[arXiv:2511.15186](https://arxiv.org/abs/2511.15186)） | 用 **CXAS** + RadEdit + YOLO **造标注** | 数据生成流水线；不是 QaTa 上感染模型的推理门控/一致性 |
| **CheXanatomy**（MICCAI 2026） | 解剖监督进 VLM | 报告/VL，非感染 Dice |
| **ASCE-XAI** / anatomic boundary-aware explanation | 肺 mask 约束 Grad-CAM | **分类 + 解释**，非文本引导分割 |
| Zone-aware pneumonia classification | YOLO「叶」框 + 分区分类 | 分类；且 CXR「五叶」多为近似框 |
| NCT-CXR | 解剖约束增强 | 异常分割增强，非语言引导 |
| 经典 COVID 流水线 | 先肺后感染 | 无文本模态；可引用为「肺∩感染」先例 |

### 2.4 可写进 Introduction 的差异化

1. 现有 QaTa 多模态把解剖 **压缩成文本/向量**；我们引入 **可检验的像素级解剖**（CXAS）。  
2. 不只刷平均 Dice，还输出 **zone 级解释**，并服务 **错误文本拒识**（文本 upper left vs 占用全在 lower）。  
3. 与 MIMIC-ILS 的 CXAS 用法不同：他们用解剖 **造数据**；我们用解剖 **约束/校验** 已有语言引导分割器。

---

## 3. 建议最小实验（不动训练也能出数）

**本机部署入口（2026-12-04）**

```bash
bash scripts/setup_cxas.sh                          # conda env cxas (py310) + editable install
nohup bash scripts/run_cxas_export_queue.sh \       # 等 GPU≥9GB → smoke → 全 test
  > outputs/matrix_logs/cxas_export.nohup 2>&1 &
# 缓存：outputs/anatomy/qata_test/{stem}_lung.npz + _zones.npz
# 读缓存：agent_prompt/cxas_io.py（convert/viz 自动优先）
```

```text
1. 装 CXAS → QaTa test 出 lung + zones
2. 对 rich_pct100 / base 预测做 M ∩ lung → 表：Dice / FP outside lung / tiny
3. occupancy vs 文本 location → AUROC（gt vs flip_lat）
4. 与 lung_zones.py 几何分区对照一行
```

训后可选：多任务解剖头、或 zone 偏好软先验（COVID 分布可消融开关）。

---

## 4. 与错误文本 / 小灶线的关系

```
Phase A 错误文本协议 ──┐
Phase B 几何一致性   ←── CXAS zone occupancy（本线主力）
解剖门控 M∩lung      ──→ 减肺外假阳（对 tiny 召回帮助有限）
小灶召回             ──→ 仍靠 stage4 / inverse weighting / crop_v2
```
