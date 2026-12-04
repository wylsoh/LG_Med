# Pending / completed gran+hier runs (2026-12-03)

> 代码在 **`main`**（同步分支 `cursor/agent-prompt-loop-6758`）。  
> **P0（2026-12-04）**：**少数据** — `bash scripts/launch_matrix.sh --pct 25 --cells notext,loc,full`（或 `--preset paper15`）。  
> **并行原则**：`MEM_PER_JOB_MIB=10000 MAX_PARALLEL=4`；锁 `outputs/matrix_logs/<abbr>.lock`。  
> **P1**：CXAS 后处理门控（`scripts/eval_cxas_lung_gate.py`）。  
> **Skip policy**：已有 `outputs/runs/*_<abbr>/eval/metrics.json`（含 `test_dice`）则勿重跑。  
> 旧队列脚本在 `misc/archive/scripts/`。
---

## 0. 新机准备（一次）

```bash
git clone https://github.com/wylsoh/LG_Med.git && cd LG_Med
git checkout main && git pull

# 数据与权重（路径与 config 默认一致，可改 yaml）
# ../autodl-tmp/data/QaTa-COV19-v2/{Train,Test,prompt}
# ./lib/BiomedVLP-CXR-BERT-specialized/pytorch_model.bin
# ./lib/convnext-tiny-224/pytorch_model.bin

# 建议把 runs 放到大盘，避免系统盘打满（ckpt≈1GB/格）
mkdir -p /root/autodl-tmp/LG_Med/runs
ln -sfn /root/autodl-tmp/LG_Med/runs outputs/runs

pip install -r requirements.txt   # 按本机 CUDA 对齐 torch
```

磁盘经验：每格训练约 **1GB ckpt**；gran×4 + hier×2 ≈ **6GB+**；不要并行写太多 ckpt。

---

## 1. 论文 Table-3 文本粒度重训（优先）

**协议**：每档文本**单独重训**（非冻结换文）· bs=32 · lr=3e-4 · 100% train · `evaluate.py`。

| ID | 文本 | config | 产出 abbr |
|----|------|--------|-----------|
| gran_notext | 空文本 | `config/training_gran_no_text.yaml` | `gran_notext` |
| gran_natqty | 性质+数量 | `config/training_gran_natqty.yaml` | `gran_natqty` |
| gran_loc | 仅方位 | `config/training_gran_loc.yaml` | `gran_loc` |
| gran_full | 完整三句 | `config/training_gran_full.yaml` | `gran_full` |

```bash
# 生成 CSV → data/qata_prompt_granularity/（gitignore，仅本机）
python3 scripts/generate_granularity_csvs.py

# 统一 launcher（串行 / 并行）
bash scripts/launch_matrix.sh --pct 100 --cells notext,natqty,loc,full --serial
# bash scripts/launch_matrix.sh --pct 100 --cells notext,natqty,loc,full
```

填表：`experiments/RESULTS_TABLE.md` §8 与本文件 §5。

对照论文 Table 3（重训口径 Acc/Dice/Jaccard）：w/o text · stage1+2 · stage3 · full。

---

## 2. 分层文本注入（A）+ 余弦对齐（B）

依赖：原 `prompt/{train,test}.csv`（完整三句）；`QaTa(text_slots=True)` 运行时拆槽。

| ID | 内容 | config | abbr |
|----|------|--------|------|
| **hier** | nature→decoder16，quantity→decoder8，location→decoder4 | `config/training_hier.yaml` | `hier` |
| **hiercos** | A + 每层 cosine gate / InfoNCE（λ=0.1） | `config/training_hier_cosine.yaml` | `hiercos` |

```bash
# GPU 空闲后串行（建议在 gran 全部结束后）
WAIT_GPU=1 bash scripts/run_hier_experiments.sh

# 或分别：
# python -u train.py --config ./config/training_hier.yaml --exp_name hier --no_log_val_images
# python -u evaluate.py --config ./config/training_hier.yaml --ckpt outputs/runs/<..._hier>/checkpoints/best.ckpt
# 同理 hiercos / training_hier_cosine.yaml
```

代码：`utils/model_hier.py` · `utils/text_slots.py` · `engine/wrapper.py`（`model_variant`）。

建议对照：**gran_full**（同分布全文）与 **base_pct100 / L-Base32**。

---

## 3. 可选：SSL v2 再生 + 重训

旧 SSL v0 伪标签差（已矩阵验证差）。v2 脚本：`scripts/generate_ssl_prompts.py`（空提示分割→`prompts_from_mask`→QC）。

```bash
# 需可用的 base ckpt（如 save_model/base_pct100_best.ckpt 或 base_best.ckpt）
python3 scripts/generate_ssl_prompts.py \
  --ckpt ./save_model/base_best.ckpt \
  --split both \
  --report ./data/qata_prompt_enriched/ssl_prompt_report.json

# 再训一格验证（例 100%）
bash scripts/run_pct_cell.sh ssl 100
```

非阻塞主线；gran + hier 优先。

---

## 4. 一键队列（新机推荐）

```bash
cd /root/LG_Med
git pull origin main
mkdir -p outputs/matrix_logs /root/autodl-tmp/LG_Med/runs
ln -sfn /root/autodl-tmp/LG_Med/runs outputs/runs

nohup bash -c '
  set -e
  python3 scripts/generate_granularity_csvs.py
  bash scripts/run_granularity_retrain.sh
  WAIT_GPU=1 bash scripts/run_hier_experiments.sh
' > outputs/matrix_logs/pending_all_nohup.log 2>&1 &

echo $! > outputs/matrix_logs/pending_all.pid
tail -f outputs/matrix_logs/pending_all_nohup.log
```

跑完后把各 `outputs/runs/*_{gran_*,hier,hiercos}/eval/metrics.json` 数字贴进 `RESULTS_TABLE.md`。

---

## 5. 结果

### 5.1 新机 · RTX 4080 SUPER（全完）

| ID | Acc | Dice | Jaccard | run 目录 |
|----|----:|-----:|--------:|----------|
| gran_notext | 0.9696 | 0.8756 | 0.7787 | `outputs/runs/1203_1653_gran_notext_bs32` |
| gran_natqty | 0.9716 | 0.8820 | 0.7888 | `outputs/runs/1203_1657_gran_natqty_bs32` |
| gran_loc | 0.9782 | 0.9092 | 0.8335 | `outputs/runs/1203_1657_gran_loc_bs32` |
| gran_full | 0.9779 | 0.9085 | 0.8323 | `outputs/runs/1203_1820_gran_full_bs32` |
| hier | 0.9775 | 0.9070 | 0.8298 | `outputs/runs/1203_1813_hier` |
| hiercos | 0.9761 | 0.9031 | 0.8234 | `outputs/runs/1203_1837_hiercos` |

```text
host: autodl-container-e0d941905a-5f8a00a8 (RTX 4080 SUPER)
date: 2026-12-03 · finished ~19:59 CST
mode: parallel MAX_PARALLEL=3
```

### 5.2 本机 · RTX A4000（gran 完；hier/hiercos 复用 4080）

| ID | Acc | Dice | Jaccard | run 目录 |
|----|----:|-----:|--------:|----------|
| gran_notext | 0.9704 | 0.8753 | 0.7782 | `outputs/runs/1203_1531_gran_notext_bs32` |
| gran_natqty | 0.9697 | 0.8790 | 0.7842 | `outputs/runs/1203_1649_gran_natqty_bs32` |
| gran_loc | 0.9786 | 0.9106 | 0.8358 | `outputs/runs/1203_1743_gran_loc_bs32` |
| gran_full | 0.9778 | 0.9071 | 0.8301 | `outputs/runs/1203_1909_gran_full_bs32` |
| hier | 0.9775 | 0.9070 | 0.8298 | **reuse** §5.1 `1203_1813_hier`（本机 `1203_2000_hier` 已中止） |
| hiercos | 0.9761 | 0.9031 | 0.8234 | **reuse** §5.1 `1203_1837_hiercos` |

```text
host: autodl-container-76db429c66-b229d6b7 (NVIDIA RTX A4000)
date: 2026-12-03
policy: already-finished cells on 4080 are reused; do not retrain hier/hiercos here
```

---

## 6. Follow-on (sized prompts)

- Enriched CSV sized_ok: train 2767/7145 · test 775/2113
- Inference OOD (base_best, n=2113): sized Dice **0.802** (gt 0.841)
- **Retrain done**：`1203_2017_sized_bs32` · test Dice **0.9081** / Acc 0.9777 / Jac 0.8317

---

## 7. Slot precision + 单槽重训（idle 队列，不抢训速）

**原则**：GPU 上已有 `train.py` 时不加第三路；等两路训完且 mem&lt;3GB 再串行。

```bash
# 已挂：outputs/matrix_logs/idle_queue.pid
# archived: misc/archive/scripts/run_idle_experiment_queue.sh
bash scripts/launch_matrix.sh --preset backlog25
```

队列：① `slot_precision` → ② `gran_nature` → ③ `gran_quantity` → ④ **`sized_ext`** → ⑤ **`crop_ft`** → ⑥ **`crop_swap`**（已有 metrics 则 skip）。

**sized_ext（方案 A）**：compact→`about … cm`；弥漫/不规则→`with focal|moderate|extensive involvement`。  
CSV：`data/qata_prompt_enriched/{train,test}_sized_ext.csv` · `config/training_sized_ext.yaml`。

**crop_ft / crop_swap（两阶段，勿直接 crop）**：  
1. **Phase1** 全图正常训 `crop_warmup_epochs=20`（可 `init_ckpt=base_pct100`，**不 freeze**），等 val 稳定；  
2. **Phase2** 再切连通域 crop（`crop_swap` 另加 p=0.35 交换）；**test 仍整图**。  
旧跑 `1203_2322/2330`（epoch0 直接 crop+freeze）**作废**。代码：`train.py` 两阶段 · `utils/dataset_crop.py` · `config/training_crop_{ft,swap}.yaml`。

**PASS（slot）**：`S3 ≥ S1+S2 + 0.01` · `|S3−full|≤0.01` · `Δ(shuffle_S3) ≥ Δ(shuffle_S1/S2)`  

产出：`outputs/samples/slot_precision/*/metrics.json` · `outputs/runs/*_{gran_nature,gran_quantity,sized_ext,crop_ft,crop_swap}*/eval/metrics.json`

### 7.1 状态（2026-12-04 00:02）

| 项 | 状态 | 备注 |
|----|------|------|
| slot_precision | 完成 | frozen verdict 未过 |
| gran_nature | 完成 | Dice **0.8808** |
| sized / sized_ext | 完成 | sized **0.9081** · sized_ext **0.9090** |
| hierfull / hierpyr | 完成 | **0.9093** / **0.9072** |
| crop_swap | **作废→待重跑** | 旧直接 crop+freeze；改两阶段 warmup→crop |
| crop_ft | **作废→待重跑** | 同上；等 natloc/zone 空出后再挂 |
| **stage4** | 完成 | Dice **0.9079**（≈gran_full，未超 rich 0.912）· `1204_0232_stage4` |
| zone_grid | 完成 | Dice **0.9056** |

> **后续总规划**：见 [`FOLLOWON_RESEARCH_PLAN.md`](FOLLOWON_RESEARCH_PLAN.md)。  
> **优先方向（已确认）**：**P0 少数据 pct25/50**（`run_gran_pct.sh` / Wave2 gate）；**P1 CXAS 后处理** → [`ANATOMY_GUIDED.md`](ANATOMY_GUIDED.md)；难涨点勿只在 100% 上判死刑（FOLLOWON §2.5）。
| gran_quantity | **训练中** | `1203_2318_…`（脚本会自动 eval） |
| gran_natloc (G13) | **训练中** | `1203_2333_…` → 随后自动 **gran_qtyloc (G23)** |
| gran_qtyloc (G23) | 排队 | leave-one-out 队列 `pid` 在 natloc 后跑 |
| zone_fields | **训练中** | `1204_0009_…` · zone_ablation |
| zone_bands | **训练中** | `1204_0035_…` 第三路填空（free≈16GB） |
| zone_grid | 排队 | zone_ablation 在 fields 后（bands 有 placeholder skip） |
| 注意力 Fig.5 | 延后 | 用户说晚点再说 |

**残差队列**（空闲后补 eval + 缺口）：

```bash
# 已挂：outputs/matrix_logs/residual_queue.pid
# archived: misc/archive/scripts/run_residual_queue.sh
bash scripts/launch_matrix.sh --jobs "…"
```

顺序：`crop_ft` eval → 补 `gran_quantity`/`gran_natloc` metrics（若缺）→ `gran_qtyloc`（若仍缺）。

---

## 8. 肺野划分消融：上中下野 × 内中外带

对照教科书肺野图（上/中/下野 + 内/中/外带）。实现：`agent_prompt/lung_zones.py`（SGSeg/QaTa 左半分栏约定 + 每侧宽向三等分皮带）。

| abbr | 位置槽 | CSV / config |
|------|--------|----------------|
| **zone_fields** | 仅上中下野（control） | `*_zone_fields.csv` · `training_zone_fields.yaml` |
| **zone_bands** | 仅内中外带 | `*_zone_bands.csv` · `training_zone_bands.yaml` |
| **zone_grid** | 上中下 × 内中外 | `*_zone_grid.csv` · `training_zone_grid.yaml` |

```bash
# 生成 enriched 列 + 导出三格 CSV + 串行重训（等 GPU free≥9.5GB）
bash scripts/run_zone_ablation.sh
# 只生成：
bash scripts/run_zone_ablation.sh --gen-only
```

enriched 列：`Description_mask_bands` / `Description_mask_grid`（与 classic/rich/sized 并列）。

### 8.1 原文上中下 → 内中外（Fig.4 对齐）— **简单半幅几何（已挂训）**

保留 QaTa 原文 nature/quantity；半幅（外侧 inset ~28%）三等分 → 感染占用 → 紧框（同 fields 风格）。

```bash
python scripts/convert_qata_fields_to_bands.py --split both
# 训练+eval：config/training_zone_bands_from_gt.yaml · abbr zone_bands_gt
# 日志：outputs/matrix_logs/zone_bands_gt.log · run 1204_0308_…
```

产物：`data/qata_prompt_enriched/{train,test}_from_fields_bands.csv` · `outputs/samples/conceptual_zones/`

| 项 | 状态 | 备注 |
|----|------|------|
| convert（simple inset half） | **完成** | train changed 5922/7145 · test 1817/2113 |
| **zone_bands_gt** | **训练中** | `1204_0308_…` · 简单半幅 I/C/O |
| conceptual viz | 已出 | 窄框；有 CXAS 缓存后自动改用肺轮廓 |

### 8.2 CXAS 解剖辅助框选（部署中）

工具：https://github.com/ConstantinSeibold/ChestXRayAnatomySegmentation · 需 **Python≥3.10** → conda env `cxas`。

```bash
bash scripts/setup_cxas.sh
# 等 GPU 空闲（≥9GB）后自动 smoke→全 test：
nohup bash scripts/run_cxas_export_queue.sh > outputs/matrix_logs/cxas_export.nohup 2>&1 &
# 手动：
conda activate cxas
python scripts/export_cxas_qata.py --split test --limit 8 --device 0   # smoke
python scripts/export_cxas_qata.py --split test --device 0            # full
```

| 项 | 状态 | 备注 |
|----|------|------|
| conda env `cxas` + clone | **完成** | py310 · `/root/autodl-tmp/ChestXRayAnatomySegmentation` · `HF_ENDPOINT=hf-mirror` |
| `scripts/export_cxas_qata.py` | **已写** | → `outputs/anatomy/qata_{split}/{stem}_{lung,zones}.npz` |
| `agent_prompt/cxas_io.py` | **已写** | 用 `image_*` 键（本仓左右=图半幅≠解剖） |
| QaTa **test** 全量导出 | **进行中** | ~1.7 img/s · followon pid → viz + **train** 导出 |
| QaTa **train** 全量导出 | **排队** | followon 在 test 后自动跑 · ~70 min |
| CXAS 几何重转+训 | **排队** | `scripts/run_zone_bands_cxas.sh`（test≥2000 后） |

**服务器续费建议（2026-12-04 ~03:40）**

| 目标 | 建议再开 | 覆盖 |
|------|----------|------|
| 最低 | **+1.5 h** | CXAS test 完 + `zone_bands_gt` eval |
| 推荐 | **+3 h** | + CXAS train 导出 + 开始 `zone_bands_cxas` |
| 稳妥 | **+5 h** | + `zone_bands_cxas` 训完/eval + hiercos 收尾 |

详见 [`ANATOMY_GUIDED.md`](ANATOMY_GUIDED.md)。

