# Agent 提示词实验 — 会话交接（接着跑）

> 新开 Cursor 会话时：**先读本文**，再读 `runs/EVAL_SUMMARY.md`。  
> 文献与 QaTa SOTA 对照：`LITERATURE.md`。  
> **全实验 Acc/Dice/Jaccard 对比总表**：[`experiments/RESULTS_TABLE.md`](../experiments/RESULTS_TABLE.md)  
> 分支：`cursor/agent-prompt-loop-6758` · PR：https://github.com/wylsoh/LG_Med/pull/3

---

## 1. 在做什么

在 LanGuideMedSeg（QaTa 三句提示：性质 / 数量 / 方位）上接一个**最小自修正智能体**：

```
影像粗特征 → PromptAgent.draft →（伪 mask 或真实分割）反馈 → refine → FINAL PROMPT
```

研究动机（与论文线衔接）：
- 方位句对分割贡献最大；推理时可用图像估计方位先验，不必依赖报告。
- 文本依赖 / extent leakage：更好提示是否真能提升分割，需 **real Dice** 验证。
- 目标不是完整 Cap2Seg，而是先把「生成提示 → 回灌」接口与评估跑通。

---

## 2. 两套环境（别混）

| 环境 | 有什么 | 能跑什么 |
|------|--------|----------|
| **本仓库 Cloud / 无 GPU** | 仅代码 +（可选）文本 CSV | `demo_agent_loop.py`、`eval_agent_metrics.py`（**代理** painter Dice） |
| **AutoDL `/root/LG_Med`** | `../autodl-tmp/data/QaTa-COV19-v2/`、`save_model/medseg.ckpt`、GPU | 上列全部 + **`eval_agent_langguide.py`（真实 LanGuide Dice）** |

Cloud Agent **无法** SSH 到 AutoDL；真实分割必须在服务器终端跑，或在 AutoDL 上 `agent worker start` 后再让 Cloud Agent 代跑。

服务器数据路径（见 `config/training.yaml`）：

```text
../autodl-tmp/data/QaTa-COV19-v2/prompt/{train,test}.csv
../autodl-tmp/data/QaTa-COV19-v2/{Train,Test}/Images|GTs
./save_model/medseg.ckpt
./lib/BiomedVLP-CXR-BERT-specialized   # 需 pytorch_model.bin
./lib/convnext-tiny-224                # 需 pytorch_model.bin
```

---

## 3. 一键命令

### A. 无 GPU：提示准确性 + 代理 Dice

```bash
cd /root/LG_Med   # 或仓库根目录
# 若还没有文本 CSV（data/ 被 gitignore）：
pip install pandas openpyxl gdown
python3 scripts/prepare_qata_prompt_csv.py

python3 demo_agent_loop.py --profile bilateral --bad-init --rounds 2
python3 eval_agent_metrics.py --csv data/qata_prompt/test.csv \
  --out agent_prompt/runs/eval_qata_test.json
python3 eval_agent_metrics.py --csv data/qata_prompt/mosmed_test.csv \
  --out agent_prompt/runs/eval_mosmed_test.json
```

### B. AutoDL：真实 LanGuide Dice（优先下一步）

```bash
cd /root/LG_Med
git fetch origin && git checkout cursor/agent-prompt-loop-6758 && git pull

bash scripts/run_agent_eval_on_autodl.sh 64
# 全量 test ≈2113：
python eval_agent_langguide.py --out agent_prompt/runs/eval_langguide_test.json
```

对比条件：`empty_generic` / `bad_init` / `agent_draft` / `agent_refined` / `gt_text`。

跑完后把 `eval_langguide_*.json` 与终端表贴进 `runs/`，并更新本文 §5「待填」。

---

## 4. 已有结果（代理，已入库）

详见 `runs/EVAL_SUMMARY.md`。摘要：

**QaTa test n=2113 — prompt vs GT**

| condition | nature | qty | locJac | slot |
|-----------|-------:|----:|-------:|-----:|
| noisy_draft | 0.805 | 0.653 | 0.722 | 0.626 |
| refined | **0.973** | 0.504 | **0.998** | **0.825** |

**Proxy Dice（painter，非 LanGuide）**

| condition | Dice |
|-----------|-----:|
| empty_generic | 0.226 |
| agent_draft | 0.815 |
| agent_refined | **1.000** |

要点：
- refine **强修方位 / laterality**；quantity 常下降（GT 写 “two areas” 却列 “all left/right lung”）。
- 代理 Dice 说明「方位对齐的提示」对**服从文本的分割器**有增益；**不等于**真实模型 Dice。

产物文件：
- `runs/demo_results.txt` — dry-run
- `runs/eval_qata_test.{json,log}` / `eval_mosmed_test.{json,log}`
- `runs/EVAL_SUMMARY.md`

---

## 5. 真实 LanGuide 结果（已填）

全量 QaTa test，`eval_agent_langguide.py` → `runs/eval_langguide_test.json`。

| condition | Dice | IoU | n | 备注 |
|-----------|-----:|----:|--:|------|
| empty_generic | 0.497 | 0.361 | 2113 | 空泛模板提示 |
| bad_init | 0.437 | 0.303 | 2113 | 固定错误方位 |
| agent_draft | 0.667 | 0.537 | 2113 | 粗特征 draft |
| agent_refined | **0.719** | **0.607** | 2113 | GT-mask oracle 反馈 refine |
| gt_text | 0.839 | 0.753 | 2113 | 数据集原文（上界参考） |

要点：
- **refined > draft > empty > bad**：真实分割上也有提示质量增益，但远低于代理 painter 的 1.0。
- refined 距 gt_text 仍有 **~0.12 Dice**；闭环目前用 GT mask 作反馈，偏乐观。
- smoke（n=64）趋势一致：见 `runs/eval_langguide_smoke.json`。

**全量 test（n=2113，主表）**

| condition | Dice | IoU | n |
|-----------|-----:|----:|--:|
| empty_generic | 0.497 | 0.361 | 2113 |
| bad_init | 0.437 | 0.303 | 2113 |
| agent_draft | 0.667 | 0.537 | 2113 |
| **agent_refined** | **0.719** | **0.607** | 2113 |
| gt_text | 0.839 | 0.753 | 2113 |

**smoke n=64**：empty 0.534 / bad 0.376 / draft 0.665 / refined 0.725 / gt 0.829（与全量趋势一致）。

解读：
- draft 相对 empty **+0.17 Dice**；refine 再 **+0.05** → agent 提示对真实分割有帮助。
- refined 仍低于 gt_text **约 0.12** → 提示质量/特征仍是瓶颈。
- bad &lt; empty → 错误方位提示有害（与「方位主导」一致）。
- 代理 painter 上 refined≈1.0 不能外推；以本表为准。

记录：

```text
2026-11-29 AutoDL /root/LG_Med  (full rerun verified)
ckpt: ./save_model/medseg.ckpt
device: cuda
n: 2113 / 2113 test
branch: cursor/agent-prompt-loop-6758
artifact: agent_prompt/runs/eval_langguide_test.json
log: agent_prompt/runs/eval_langguide_test.log
smoke: agent_prompt/runs/eval_langguide_smoke.json (n=64)
```

---

## 6. 代码地图

| 路径 | 作用 |
|------|------|
| `agent_prompt/features.py` | 粗视觉线索（区/侧别/热点） |
| `agent_prompt/cues_from_text.py` | 从 GT 文本构造/扰动线索 |
| `agent_prompt/prompt_agent.py` | rule / openai 生成与 refine |
| `agent_prompt/feedback.py` | 提示 vs mask 一致性 |
| `agent_prompt/metrics.py` | slot 分 + painter Dice |
| `agent_prompt/loop.py` | 闭环调度 |
| `agent_prompt/langguide_bridge.py` | `segment_fn` 钩子 |
| `demo_agent_loop.py` | 无 torch demo |
| `eval_agent_metrics.py` | 文本/代理评估 |
| `eval_agent_langguide.py` | **服务器真实 Dice** |
| `scripts/prepare_qata_prompt_csv.py` | LViT xlsx → CSV |
| `scripts/run_agent_eval_on_autodl.sh` | AutoDL smoke |

---

## 7. 已知坑

1. **`data/` 被 gitignore**：文本 CSV 不进库，新机器需 `prepare_qata_prompt_csv.py`。  
2. **代理 ≠ 真实**：painter 只画肺区，refine 对 GT 几何几乎必满分。  
3. **quantity 指标**：几何一致与原文数字措辞冲突；汇报时以 locJac / nature 为主，qty 单独解释。  
4. **粗特征很弱**：`extract_visual_cues` 是亮度启发式，不是 ConvNeXt；上真实实验后应用更强特征或用分割反馈闭环。  
5. **权重未入库**：`*.ckpt` / `pytorch_model.bin` gitignore；AutoDL 本机应已有。  
6. **`experiments/` 大量文档被 gitignore**：进度长文在本机 `experiments/docs/`，不依赖 Cloud 可见。

---

## 8. Mask 接地的更准/更丰富训练提示（进行中）

原 QaTa 文本几乎只有 Bilateral/Unilateral + 数量 + 肺区。已从 **GT mask** 生成几何对齐提示，并加短 extent 词（仍适配 CXR-BERT `max_length=24`）：

| 变体 | 例子 | 用途 |
|------|------|------|
| `Description` | 原 LViT 标注 | 基线 |
| `Description_mask_classic` | 同模板，方位/侧别来自 mask | 更准的三槽训练标签 |
| `Description_mask_rich` | `Extensive/Moderate/Focal` + 同上 | 比「就两个性质词」更有区分度 |
| `Description_mask_sized` | classic + `about 0.6 cm` / `about 2.5 x 1.8 cm`（QC 通过才加） | 仿报告尺寸细节；弥漫灶不加数字 |

产物（`data/` gitignore，仅本机）：
- `data/qata_prompt_enriched/{train,test}.csv` — 三列并存  
- `data/qata_prompt_enriched/train_{classic,rich}.csv` — 可直接当 `Description` 训练  
- `scripts/generate_training_prompts.py` / `export_prompt_csv_for_training.py`  
- `agent_prompt/rich_prompts.py`  
- 全量：`runs/eval_prompt_variants_test.json`（n=2113，**未重训**，2026-12-02）
- smoke：`runs/eval_prompt_variants_smoke.json`（n=128）

| condition | Dice | IoU | n | 备注 |
|-----------|-----:|----:|--:|------|
| gt_original | 0.841 | 0.756 | 2113 | `base_best`，2026-12-03 |
| mask_classic | 0.829 | 0.737 | 2113 | OOD −0.012 |
| mask_rich | 0.813 | 0.717 | 2113 | OOD −0.028 |
| mask_sized | 0.802 | 0.707 | 2113 | OOD −0.039；尺寸句 |

解读：冻结权重仍偏原分布；sized 掉点最大。rich 已配对重训对齐（见下）；**sized 重训进行中**（`1203_2017_sized_bs32`）。产物：`runs/eval_prompt_variants_sized_test.json`。
### Rich 重训结果（已完成，2026-12-01）

| 条件 | ckpt | Acc | Dice | Jaccard |
|------|------|----:|-----:|--------:|
| baseline original | `medseg.ckpt` | 0.9780 | 0.9079 | 0.8314 |
| **rich 重训** | `medseg_rich.ckpt` | 0.9777 | **0.9085** | **0.8323** |

训练：bs=16, lr=3e-4, best epoch **34**, early-stop **54**；配置 `config/training_rich.yaml`。  
与 baseline 几乎持平 → 配对重训可消除 OOD。全表见 `experiments/RESULTS_TABLE.md`。

### 论文协议 bs32 重训（已完成，2026-12-01）

| 条件 | ckpt | Acc | Dice | Jaccard |
|------|------|----:|-----:|--------:|
| **L-Base32** | `base_rt_best.ckpt` | 0.9777 | **0.9073** | **0.8303** |

训练：bs=**32**, lr=3e-4, best epoch **23**（val_dice 0.8793）, early-stop **43**；配置 `config/training_paper_bs32.yaml`。  
产物：`outputs/runs/1201_0106_base_rt_bs32/`（自旧 `conditions/` 迁入）。与 L-Base 同量级。

---

## 8.1 实验产物布局（精简，对齐上游）

新 run：`outputs/runs/<MMDD_HHMM>_<abbr>/`（`INFO.txt` + `checkpoints/epochXX_dice*.ckpt` + Lightning `lightning_logs/`）。  
**不再**默认做 `code_snapshot` / `experiments/conditions` 双写。  
总表：`experiments/RESULTS_TABLE.md`；命名：`experiments/EXPERIMENT_NAMING.md`。  
旧 conditions 归档只读；历史快照：`python scripts/restore_code_snapshot.py <run_dir>`。  
遗留 run 迁入：`python scripts/migrate_legacy_run.py <old_run_dir> --abbr ...`。

## 8.2 自监督文本增强 + 数据量矩阵（进行中）

- Refine：**优先 laterality/location**；quantity 仅 `|Δ|≥2` 才改（`quantity_abs_tol=2`）。
- SSL CSV：`scripts/generate_ssl_prompts.py` → `data/qata_prompt_enriched/{train,test}_ssl.csv`（反馈=冻结 `base_best` 预测 mask）。
- 训练子集：`QaTa(train_data_pct=25|50|100, subset_seed=42)`；配置见 `config/training.yaml` / `training_rich.yaml` / `training_ssl.yaml`。
- 矩阵：`bash scripts/run_pct_matrix_parallel.sh`（默认 `MAX_PARALLEL=3`）或串行 `run_pct_matrix.sh`；单格 `run_pct_cell.sh <base|rich|ssl> <25|50|100>`。`evaluate.py --ckpt` 避免抢 `medseg` 软链。
- 磁盘：系统盘仅 ~30G；`outputs/runs` → `/root/autodl-tmp/LG_Med/runs`。并行过多会 `No space left`（ckpt≈1GB×双份）。`train.py` 对 `save_model/` / `best.ckpt` 改为 symlink。
- 总表占位：`experiments/RESULTS_TABLE.md` §7。

## 8.3 论文 Table-3 粒度重训（进行中）

按粒度**分别重训**（非冻结换文）：`no_text / nature_quantity / location / full`，bs=32。  
脚本：`bash scripts/run_granularity_retrain.sh`（`WAIT_GPU=1`）。  
CSV：`data/qata_prompt_granularity/`；配置：`config/training_gran_*.yaml`。

## 8.4 分层文本注入 + 余弦对齐 + 粗→细金字塔

- `hier` / `hiercos`：已测完（见 RESULTS_TABLE §8）。
- `hier_full`：深层灌全文、浅层 full⊙location（进行中）。
- **`hier_pyramid`**：跟原文 **3 个 GuideDecoder**（Table 2）；ConvNeXt 四特征只作 skip。深度监督 pred16/8/4 + final（**14→28→56→224**）+ `hier_full` 文本路由；TB `val/coarse_to_fine_3guidedecoder_*`；`scripts/viz_coarse_to_fine.py`。

观察建议选图：① Focal 单侧小结节；② Bilateral 多灶；③ Extensive 大片实变；④ 难例（卫星灶只在细层出现）。

- **A `hier`**：nature→decoder16，quantity→decoder8，location→decoder4（`utils/model_hier.py`，`config/training_hier.yaml`）。
- **B `hiercos`**：A + 每层 cosine gate / InfoNCE（`cosine_loss_weight=0.1`，`config/training_hier_cosine.yaml`）。
- 数据集：`QaTa(..., text_slots=True)`；脚本：`WAIT_FOR_PID=<gran> WAIT_GPU=1 bash scripts/run_hier_experiments.sh`。

## 9. 建议的下一刀实验（按优先级）

1. ~~**AutoDL 跑通** `eval_agent_langguide.py`，填 §5。~~ **已完成**（全量 n=2113）。  
2. ~~生成 mask-classic / mask-rich 训练 CSV + **rich 重训并 evaluate**。~~ **已完成**（见 §8）；可选再训 **mask_classic**。  
3. ~~**论文协议 bs32 baseline 重训 + evaluate**。~~ **已完成**（L-Base32 Dice 0.9073）。  
4. ~~改 refine（少改 quantity）+ 真实 `segment_fn` 闭环生成 SSL 文本。~~ **代码已完成**；全量 SSL CSV / 9 训矩阵见 §8.2。  
5. ~~跑满矩阵并填 RESULTS_TABLE §7。~~ **已完成**（ssl v0 差；可选 SSL v2）。  
6. ~~论文粒度重训 `gran_*` + `hier` / `hiercos`。~~ **已完成**（RESULTS_TABLE §8；loc≈full≃0.909）。  
7. **进行中**：mask_sized 配对重训 + evaluate（`1203_2017_sized_bs32`）。  
8. **进行中**：`hier_full`（深层全文 + 中层 quantity + 浅层 full⊙location，bs32）对照旧 hier。  
9. **排队**：`hier_pyramid` 粗→细深度监督（`config/training_hier_pyramid.yaml`；GPU 空闲后自动训；可视化 `scripts/viz_coarse_to_fine.py`）。  
10. 可选：SSL v2 再生再训；OpenAI backend 措辞多样性。

---

## 10. 给新会话 / 新服务器的开场提示（可复制）

```text
请读 experiments/PENDING_RUNS.md（待跑清单）、agent_prompt/CONTINUE.md、
experiments/RESULTS_TABLE.md。分支 main。
优先：bash scripts/run_granularity_retrain.sh
然后：WAIT_GPU=1 bash scripts/run_hier_experiments.sh
把 metrics.json 填回 RESULTS_TABLE / PENDING_RUNS 占位表。
```
