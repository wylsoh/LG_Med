# 实验条件（conditions）

每种实验设定一个条件桶，下面挂多次尝试（runs）。**每次 run 会冻结当时代码**（`code_snapshot/` + `code_version.json` + 可选 `git_diff.patch`），便于回溯。

```text
experiments/conditions/
  baseline_qata/          # 原始三槽提示
  rich_prompt/            # mask 接地 + Focal/Moderate/Extensive
  mask_classic/           # mask 接地、仍用经典三槽
  agent_prompt_eval/      # 智能体提示评估（非重训）
    README.md
    data_ref.json
    runs/
      <MMDD_HHMM>_<abbr>/          # 如 1201_0117_rich；bs≠16 加 _bs32；重名 _2
        code_snapshot/
        code_version.json
        config.yaml
        meta.json
        checkpoints/
        logs/
        eval/
```

总索引：[`../REGISTRY.md`](../REGISTRY.md)  
命名规范（SSL4MIS 风格）：[`../EXPERIMENT_NAMING.md`](../EXPERIMENT_NAMING.md)  
发布权重：`../models/{dataset}/{exp}/{model}/`（`*_best_model.ckpt` + `epoch*_dice*.ckpt`）

初始化 / 归档旧产物：

```bash
python scripts/init_experiment_conditions.py
python scripts/init_experiment_conditions.py --archive-rich-legacy
```
