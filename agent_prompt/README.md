# Agent Prompt Loop（简单接入）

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

## 接回 LanGuideMedSeg

在有 checkpoint 与依赖的环境：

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

## 文件

| 文件 | 作用 |
|------|------|
| `features.py` | 粗视觉线索（区/侧别/热点数） |
| `prompt_agent.py` | rule / openai 生成与修正提示 |
| `feedback.py` | 提示 vs mask 一致性 |
| `loop.py` | 闭环调度 |
| `langguide_bridge.py` | 真实分割钩子（可选） |

## 现状与边界

- 当前默认是 **rule agent + 伪 mask**，用来验证闭环接口。
- 粗特征不是 ConvNeXt；真实实验请换 `segment_fn` / 更强特征。
- 这不是完整 Cap2Seg；目标是先把「智能体生成提示 → 回灌」跑通。
