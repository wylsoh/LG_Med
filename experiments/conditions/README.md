# conditions/（历史归档）

旧「按条件分桶 + code_snapshot」布局。**新训练不再写入这里。**

当前入口：

- 训练 / 评估产物 → `outputs/runs/<MMDD_HHMM>_<abbr>/`
- 命名说明 → [`../EXPERIMENT_NAMING.md`](../EXPERIMENT_NAMING.md)
- 总表 → [`../RESULTS_TABLE.md`](../RESULTS_TABLE.md)
- TensorBoard → `tensorboard --logdir outputs/runs/<run>/lightning_logs`

本目录下已有 runs 仍可查阅；回溯旧快照：`python scripts/restore_code_snapshot.py <run_dir>`。
