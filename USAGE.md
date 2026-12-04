# LG_Med 使用说明

文本引导的 COVID-19 胸片感染区分割（LanGuideMedSeg / MICCAI 2023）。

## 目录

```
LG_Med/
├── train.py / evaluate.py     # 唯一根入口
├── config/                    # 超参 YAML
├── engine/ · utils/           # Lightning / 模型 / 数据 / 训练辅助
├── scripts/
│   ├── launch_matrix.sh       # 统一显存感知训评
│   ├── _common.sh             # 锁 / 指标 / GPU 等待
│   └── run_gran_pct*.sh       # gran 薄封装
├── experiments/
│   ├── RESULTS_TABLE.md       # 结果总表
│   ├── PENDING_RUNS.md        # 待跑
│   └── FOLLOWON_RESEARCH_PLAN.md
├── agent_prompt/              # 提示闭环包 + eval CLI
└── misc/archive/              # 旧脚本/文档（勿再散回根目录）
```

## 环境

```bash
pip install -r requirements.txt
# CXR-BERT / ConvNeXt → ./lib/...（见 config/training.yaml）
# 数据 → ../autodl-tmp/data/QaTa-COV19-v2/{Train,Test,prompt}
ln -sfn /root/autodl-tmp/LG_Med/runs outputs/runs   # 建议大盘
```

## 训练 / 测试

```bash
python train.py --config ./config/training.yaml --exp_name base
python train.py --config ./config/training.yaml --exp_name base_pct25 \
  --train_data_pct 25 --subset_seed 42 --no_log_val_images

python evaluate.py --config ./config/training.yaml --ckpt save_model/base_best.ckpt
```

产物：`outputs/runs/<MMDD_HHMM>_<abbr>/`（checkpoints、TensorBoard、`eval/metrics.json`）。

## 少数据矩阵（当前 P0）

```bash
# gran Wave1 @ 25%
bash scripts/launch_matrix.sh --pct 25 --cells notext,loc,full

# 论文可比 15%
bash scripts/launch_matrix.sh --preset paper15

# backlog（rich / stage4 / 其余 gran）
bash scripts/launch_matrix.sh --preset backlog25

# 环境：MEM_PER_JOB_MIB=10000 MAX_PARALLEL=4
```

少数据协议：train CSV 前 80%（5716）后再按 `train_data_pct` + `subset_seed` 抽样；主指标为同 pct 下 ΔDice。

## Agent 提示闭环

```bash
python3 agent_prompt/demo_agent_loop.py
python3 agent_prompt/eval_agent_metrics.py --csv data/qata_prompt/test.csv \
  --out agent_prompt/runs/eval_qata_test.json
python3 agent_prompt/eval_agent_langguide.py --out agent_prompt/runs/eval_langguide_test.json
```

细节见 `agent_prompt/README.md`；实验数字见 `experiments/RESULTS_TABLE.md`。

## TensorBoard

```bash
tensorboard --logdir outputs/runs --host 0.0.0.0 --port 6006
```
