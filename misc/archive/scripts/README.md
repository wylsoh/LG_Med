# Archived one-off / duplicate queue scripts

Kept for rollback. Prefer:

- `scripts/launch_matrix.sh` — unified VRAM-aware launcher
- `scripts/_common.sh` — shared lock / metrics / train-eval helpers
- `scripts/run_gran_pct.sh` / `run_gran_pct_parallel.sh` — thin gran wrappers
- `scripts/run_notext_verify_queue.sh` — frozen no-text verification
- `scripts/run_pct15_parallel.sh` — thin `--preset paper15` wrapper

`run_pct15_parallel.sh.bak_running` is the pre-cleanup full script (copy made while jobs were live).
