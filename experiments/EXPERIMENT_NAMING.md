# 实验 / 权重命名（再精简）

对齐 [SSL4MIS](https://github.com/HiLab-git/SSL4MIS)：目录能看懂即可。  
`lr`、默认 `bs=16`、完整说明放在 `meta.json` / `config.yaml`。

---

## 缩写

| 全称 | 缩写 |
|------|------|
| baseline / baseline_qata | `base` |
| rich_prompt | `rich` |
| mask_classic | `classic` |
| agent_prompt_eval | `agent` |
| retrain | `rt` |
| eval / evaluate | `e` |
| langguide | `lg` |
| original_prompt | `orig` |

---

## 1. Run 目录

时间戳只要 **月日_时分**（不要年份）：

```text
experiments/conditions/<condition>/runs/
  1201_0117_rich/
  1201_0117_base_rt_bs32/     # 仅 bs≠16 带 bs
  1201_0117_rich_2/           # 重名递增
    INFO.txt                  # 人读声明（key: value）
    meta.json
    config.yaml
    checkpoints/
      epoch12_dice0.8912.ckpt
      best_model.ckpt
    logs/train.log
```

| 写进目录名 | 写进 INFO.txt |
|------------|---------------|
| `MMDD_HHMM`、缩写名、非默认 bs | 完整时间、lr、默认 bs、csv、git、image_size… |

`INFO.txt` 示例：

```text
run: 1201_0117_rich
condition: rich_prompt
experiment: rich_prompt
phase: train
created_at: 2026-12-01T01:17:00
dataset: QaTa
method: lg
ckpt_stem: rich
batch_size: 16
lr: 3e-4
image_size: [224, 224]
train_csv: ./data/qata_prompt_enriched/train_rich.csv
test_csv: ./data/qata_prompt_enriched/test_rich.csv
config: ./config/training_rich.yaml
git_head: abcdef0
```

---

## 2. 权重短名

```text
save_model/
  base_best.ckpt
  rich_best.ckpt
  medseg.ckpt → base_best.ckpt
  medseg_rich.ckpt → rich_best.ckpt

experiments/models/QaTa/<exp>/lg/
  best_model.ckpt
  epoch12_dice0.8912.ckpt
```

权重文件本身仍**不带**时间戳（时间在 run 目录名 / `meta.created_at`）。
