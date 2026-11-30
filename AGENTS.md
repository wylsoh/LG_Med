# Agent notes for this repo

## Active experiment track: agent prompt loop

Before continuing agent-prompt / text-guided segmentation experiments, read:

1. **`agent_prompt/CONTINUE.md`** — session handoff (commands, environments, next steps, result tables to fill)
2. **`agent_prompt/runs/EVAL_SUMMARY.md`** — proxy + real LanGuide numbers
3. **`agent_prompt/LITERATURE.md`** — curated refs, what helps this work, QaTa SOTA ladder
4. **`agent_prompt/README.md`** — module overview
5. **`experiments/RESULTS_TABLE.md`** — master Acc/Dice/Jaccard comparison (paper protocol + all local/ablation/agent runs)
6. **`experiments/EXPERIMENT_NAMING.md`** — SSL4MIS-style run/ckpt naming; never save bare `medseg.ckpt` for new runs

Branch: `cursor/agent-prompt-loop-6758` · PR: https://github.com/wylsoh/LG_Med/pull/3

- No GPU / no AutoDL data → only `demo_agent_loop.py` + `eval_agent_metrics.py`
- Real LanGuide Dice → run on AutoDL via `scripts/run_agent_eval_on_autodl.sh` / `eval_agent_langguide.py`
- Project usage / baseline training: `USAGE.md`
