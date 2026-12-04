# Agent notes for this repo

## Before any code change

1. **Look first**: `ls` root / `config/` / `scripts/`; skim `AGENTS.md` + `experiments/PENDING_RUNS.md`.
2. **Don’t add clutter**: no new root CLIs, no copy-paste `run_*.sh`, no near-duplicate YAML.
3. **Don’t touch live runs**: pct locks under `outputs/matrix_logs/` and active `train.py` jobs.
4. Prefer **CLI overrides** (`--exp_name`, `--train_csv`, `--train_data_pct`) over new files.

## Layout (keep the root thin)

| Path | Role |
|------|------|
| `train.py` / `evaluate.py` | Only root train/eval entrypoints |
| `config/` | Live YAMLs only — see `config/README.md`; rest in `config/archive/` |
| `engine/` · `utils/` | Lightning wrapper, model, dataset, train helpers |
| `scripts/launch_matrix.sh` | Unified VRAM-aware train/eval launcher |
| `scripts/_common.sh` | Shared lock / metrics / GPU wait helpers |
| `experiments/RESULTS_TABLE.md` | Master Acc/Dice/Jaccard |
| `experiments/PENDING_RUNS.md` | What to run next |
| `experiments/FOLLOWON_RESEARCH_PLAN.md` | Research plan (P0=low-data) |
| `agent_prompt/` | Prompt-loop package + its CLI evals |
| `misc/archive/` | Old one-off scripts / docs |

## Active track

1. **`experiments/FOLLOWON_RESEARCH_PLAN.md`** — P0=少数据（pct15/25/50）
2. **`experiments/PENDING_RUNS.md`** — queue
3. **`experiments/RESULTS_TABLE.md`** — numbers
4. **`experiments/ANATOMY_GUIDED.md`** — CXAS post-process (P1)

```bash
bash scripts/launch_matrix.sh --pct 25 --cells notext,loc,full
bash scripts/launch_matrix.sh --preset paper15
bash scripts/launch_matrix.sh --preset backlog25
```

- Parallel: `MEM_PER_JOB_MIB=10000 MAX_PARALLEL=4`; locks in `outputs/matrix_logs/<abbr>.lock`
- Metric: ΔDice vs `base_pct*` / `gran_notext_pct*` at the same pct
- Agent demos: `python3 agent_prompt/demo_agent_loop.py`
- Usage: `USAGE.md`
