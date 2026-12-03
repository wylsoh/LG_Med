# Agent Prompt Loop（简单接入）

> **新会话接着做实验**：先读 [`CONTINUE.md`](./CONTINUE.md)（实验记忆 / 命令 / 待填真实 Dice）。  
> 已有代理结果：[`runs/EVAL_SUMMARY.md`](./runs/EVAL_SUMMARY.md)。

最小原型：从影像粗特征生成 QaTa 风格三句提示（性质 / 数量 / 方位），再用 mask 一致性反馈做 1–2 轮修正。

```
影像 / mock cues
   → PromptAgent.draft
   → (可选) LanGuide 分割 或 伪 mask
   → feedback（方位 / 数量 / laterality）
   → PromptAgent.refine
   → FINAL PROMPT
```

## 快速跑（无需 torch）

```bash
cd /path/to/LG_Med
python3 demo_agent_loop.py
python3 demo_agent_loop.py --profile left --bad-init --rounds 2
python3 demo_agent_loop.py --json
```

可选 LLM 后端（有 key 时）：

```bash
export OPENAI_API_KEY=sk-...
# 可选: export OPENAI_BASE_URL=https://api.openai.com/v1
python3 demo_agent_loop.py --backend openai --bad-init
```

## 更准 / 更丰富的训练提示（mask 接地）

不满足于只有 Bilateral/Unilateral 两档时，可从 GT mask 生成几何对齐提示，并加 Focal/Moderate/Extensive；对**紧凑病灶**还可加尺寸句（约 D cm / H×W cm，QC 不通过则不加）：

```bash
python scripts/generate_training_prompts.py --split both
python scripts/export_prompt_csv_for_training.py \
  --src data/qata_prompt_enriched/train.csv \
  --column Description_mask_sized \
  --out data/qata_prompt_enriched/train_sized.csv
# 将 training.yaml 的 train/test csv 指到对应 csv 后重训
python eval_prompt_variants.py --limit 128   # 旧权重上推理换文对比（预期原标注更高）
```

临床写法参考（中文报告意图，输出仍为英文 QaTa 模板）：`runs/refs/cxr_report_normal.jpg`、`runs/refs/cxr_report_abnormal_nodule6mm.jpg`。  
尺寸逻辑与准确度门控：`lesion_size.py`（无 DICOM spacing 时用假定 FOV=35cm；弥漫大片感染跳过数字）。

详见 `CONTINUE.md` §8。

## 接回 LanGuideMedSeg（AutoDL / 服务器）

Cloud Agent 没有 `autodl-tmp` 数据与 `medseg.ckpt`，真实 Dice 需在服务器上跑：

```bash
cd /root/LG_Med
git pull   # 或 checkout cursor/agent-prompt-loop-6758
bash scripts/run_agent_eval_on_autodl.sh 64    # 先 smoke 64 张
python eval_agent_langguide.py --out agent_prompt/runs/eval_langguide_test.json  # 全量
```

对比条件：`empty_generic` / `bad_init` / `agent_draft` / `agent_refined` / `gt_text` 的真实 LanGuide Dice。

代码钩子：

```python
from agent_prompt.loop import AgentPromptLoop, LoopConfig
from agent_prompt.langguide_bridge import build_segment_fn

seg = build_segment_fn(
    checkpoint="./save_model/medseg.ckpt",
    bert_type="./lib/BiomedVLP-CXR-BERT-specialized",
    vision_type="./lib/convnext-tiny-224",
    device="cuda",
)
loop = AgentPromptLoop(LoopConfig(max_rounds=2, backend="rule"), segment_fn=seg)
# result = loop.run(image_ndarray)
```

## 评估（仓库内可直接跑）

准备 LViT 文本标注 CSV（`data/` 被 gitignore，需本机生成一次）：

```bash
pip install pandas openpyxl gdown
python3 scripts/prepare_qata_prompt_csv.py
```

跑提示准确性 + **代理分割 Dice**（text→mask painter，不需要权重）：

```bash
python3 eval_agent_metrics.py \
  --csv data/qata_prompt/test.csv \
  --out agent_prompt/runs/eval_qata_test.json

python3 eval_agent_metrics.py \
  --csv data/qata_prompt/mosmed_test.csv \
  --out agent_prompt/runs/eval_mosmed_test.json
```

结果摘要见 `agent_prompt/runs/EVAL_SUMMARY.md`。

指标含义：
- **Prompt accuracy**：相对 GT Description 的 nature / quantity / location Jaccard / slot macro
- **Proxy Dice**：假设分割器服从提示肺区时，更好提示是否提升 Dice（**不是** LanGuide 真实 Dice）

## 文件

| 文件 | 作用 |
|------|------|
| `features.py` | 粗视觉线索（区/侧别/热点数） |
| `cues_from_text.py` | 从 GT 文本构造 / 扰动线索 |
| `prompt_agent.py` | rule / openai 生成与修正提示 |
| `feedback.py` | 提示 vs mask 一致性 |
| `metrics.py` | prompt 槽位分 + painter Dice/IoU |
| `loop.py` | 闭环调度 |
| `langguide_bridge.py` | 真实分割钩子（可选） |
| `../eval_agent_metrics.py` | 批量评估入口 |
| `../scripts/prepare_qata_prompt_csv.py` | 下载并导出文本 CSV |

## 现状与边界

- 当前默认是 **rule agent + 伪 mask**，用来验证闭环接口。
- 粗特征不是 ConvNeXt；真实实验请换 `segment_fn` / 更强特征。
- 代理 Dice 已在全量 QaTa/MosMed test 上跑通；真实 LanGuide Dice 需 `medseg.ckpt` + 影像。
- 这不是完整 Cap2Seg；目标是先把「智能体生成提示 → 回灌」跑通。
