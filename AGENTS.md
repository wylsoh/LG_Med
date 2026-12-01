# Agent notes for this repo

## Active experiment track: agent prompt loop

Before continuing agent-prompt / text-guided segmentation experiments, read:

1. **`agent_prompt/CONTINUE.md`** — session handoff (commands, environments, next steps, result tables to fill)
2. **`agent_prompt/runs/EVAL_SUMMARY.md`** — proxy + real LanGuide numbers
3. **`agent_prompt/LITERATURE.md`** — curated refs, what helps this work, QaTa SOTA ladder
4. **`agent_prompt/README.md`** — module overview
5. **`experiments/RESULTS_TABLE.md`** — master Acc/Dice/Jaccard comparison
6. **`experiments/EXPERIMENT_NAMING.md`** — lean `outputs/runs/` + dice-in-ckpt names (prefer upstream TensorBoard)

Branch: `cursor/agent-prompt-loop-6758` · PR: https://github.com/wylsoh/LG_Med/pull/3

- New train/eval → `outputs/runs/<MMDD_HHMM>_<abbr>/`；`logger=True`（原版 TB）；无默认 `code_snapshot`
- No GPU / no AutoDL data → only `demo_agent_loop.py` + `eval_agent_metrics.py`
- Real LanGuide Dice → AutoDL via `scripts/run_agent_eval_on_autodl.sh` / `eval_agent_langguide.py`
- Project usage: `USAGE.md`
