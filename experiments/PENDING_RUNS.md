# Pending / completed gran+hier runs (2026-12-03)

> 代码在 **`main`**（同步分支 `cursor/agent-prompt-loop-6758`）。  
> **新机 4080**：gran+hier+hiercos 已全部完成（§5.1）→ **主结果以此为准，可复用，不必他机重跑**。  
> **本机 A4000**：`gran_*` 四格已完成（§5.2）；`hier` / `hiercos` **停跑并复用 4080 数字**（勿重复训）。  
> **Skip policy**：任一格若本机或他机已有完整 `outputs/runs/*_<abbr>/eval/metrics.json`（含 `test_dice`），**不要重跑**；把数字同步进 `RESULTS_TABLE.md` / 本文件 §5 即可。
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

# 串行四格（训完自动 evaluate，写 outputs/runs/*/eval/metrics.json）
bash scripts/run_granularity_retrain.sh

# 或单格：
# bash scripts/run_granularity_retrain.sh notext
# bash scripts/run_granularity_retrain.sh natqty loc full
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
bash scripts/run_idle_experiment_queue.sh
```

队列：① `slot_precision` → ② `gran_nature` → ③ `gran_quantity` → ④ **`sized_ext`** → ⑤ **`crop_ft`** → ⑥ **`crop_swap`**（已有 metrics 则 skip）。

**sized_ext（方案 A）**：compact→`about … cm`；弥漫/不规则→`with focal|moderate|extensive involvement`。  
CSV：`data/qata_prompt_enriched/{train,test}_sized_ext.csv` · `config/training_sized_ext.yaml`。

**crop_ft / crop_swap**：连通域切块训练 + 块级三句；`crop_swap` 以 p=0.35 交换相似面积病灶；**冻 vision+BERT**，只训 decoder；`init_ckpt=base_pct100`；**test 仍整图** `evaluate.py`。  
代码：`utils/dataset_crop.py` · `config/training_crop_{ft,swap}.yaml`。

**PASS（slot）**：`S3 ≥ S1+S2 + 0.01` · `|S3−full|≤0.01` · `Δ(shuffle_S3) ≥ Δ(shuffle_S1/S2)`  

产出：`outputs/samples/slot_precision/*/metrics.json` · `outputs/runs/*_{gran_nature,gran_quantity,sized_ext,crop_ft,crop_swap}*/eval/metrics.json`
