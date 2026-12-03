# Agent notes for this repo

## Active experiment track: agent prompt loop

Before continuing agent-prompt / text-guided segmentation experiments, read:

1. **`experiments/PENDING_RUNS.md`** — **待跑实验清单**（新服务器优先读这个）
2. **`agent_prompt/CONTINUE.md`** — session handoff (commands, environments, next steps)
3. **`agent_prompt/runs/EVAL_SUMMARY.md`** — proxy + real LanGuide numbers
4. **`agent_prompt/LITERATURE.md`** — curated refs, QaTa SOTA ladder
5. **`agent_prompt/README.md`** — module overview
6. **`experiments/RESULTS_TABLE.md`** — master Acc/Dice/Jaccard comparison
7. **`experiments/EXPERIMENT_NAMING.md`** — lean `outputs/runs/` + dice-in-ckpt names

Branch: **`main`**（功能亦在 `cursor/agent-prompt-loop-6758`）· PR: https://github.com/wylsoh/LG_Med/pull/3

- New train/eval → `outputs/runs/<MMDD_HHMM>_<abbr>/`；`logger=True`（原版 TB）；无默认 `code_snapshot`
- Pending queue: `run_granularity_retrain.sh` → `run_hier_experiments.sh`（见 PENDING_RUNS）
- No GPU / no AutoDL data → only `demo_agent_loop.py` + `eval_agent_metrics.py`
- Real LanGuide Dice → AutoDL via `scripts/run_agent_eval_on_autodl.sh` / `eval_agent_langguide.py`
- Project usage: `USAGE.md`
