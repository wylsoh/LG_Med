# 实验 / 权重命名（精简）

对齐上游 [LanGuideMedSeg](https://github.com/Junelin2333/LanGuideMedSeg-MICCAI2023)：  
**TensorBoard** 用 Lightning 默认 `logger=True`；run 只多一层短目录 + `INFO.txt`。

---

## 缩写

| 全称 | 缩写 |
|------|------|
| baseline / baseline_qata | `base` |
| rich_prompt | `rich` |
| mask_classic | `classic` |
| ssl_prompt / self_supervised | `ssl` |
| agent_prompt_eval | `agent` |
| retrain | `rt` |
| eval | `e` |
| train_data_pct=25/50/100 | `pct25` / `pct50` / `pct100` |

数据量消融实验名示例：`base_pct50`、`rich_pct25`、`ssl_pct100`。  
并行矩阵：`bash scripts/run_pct_matrix_parallel.sh`（默认 `MAX_PARALLEL=3`；ckpt≈1GB，避免打满系统盘）。  
本机 `outputs/runs` 可链到 `/root/autodl-tmp/LG_Med/runs`。

---

## Run 目录

```text
outputs/runs/
  1201_0130_base/              # MMDD_HHMM + 缩写
  1201_0130_base_rt_bs32/      # 仅 bs≠16 带 bs
  1201_0130_base_2/            # 重名递增
    INFO.txt                   # key: value
    config.yaml
    checkpoints/
      epoch12_dice0.8912.ckpt  # 文件名带 val dice
      best.ckpt
    lightning_logs/            # 原版 TensorBoard
    eval/                      # evaluate 产物
```

| 写进目录名 | 写进 INFO.txt |
|------------|---------------|
| `MMDD_HHMM`、缩写、非默认 bs | lr、csv、git、dice… |

---

## 权重短名

```text
save_model/
  base_epoch12_dice0.8912.ckpt
  base_best.ckpt -> …
  medseg.ckpt                  # 历史别名，勿再新建裸名
```

旧 `experiments/conditions/` 仅为历史归档，新训练不再写入。
