#!/usr/bin/env bash
# Serial granularity retrain at train_data_pct (default 25).
# Usage:
#   bash scripts/run_gran_pct.sh                 # notext loc full @ 25%
#   bash scripts/run_gran_pct.sh 25 notext loc
#   bash scripts/run_gran_pct.sh 50 loc
#   WAIT_GPU=1 bash scripts/run_gran_pct.sh
# Parallel: bash scripts/run_gran_pct_parallel.sh 25 notext loc full
# Prefer: bash scripts/launch_matrix.sh --pct 25 --cells notext,loc,full --serial
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/_common.sh
source "$SCRIPT_DIR/_common.sh"
lg_med_cd_root
mkdir -p "$LOG_DIR" data/qata_prompt_granularity save_model
python3 scripts/generate_granularity_csvs.py

PCT="${TRAIN_DATA_PCT:-}"
ARGS=("$@")
if [[ ${#ARGS[@]} -gt 0 && "${ARGS[0]}" =~ ^[0-9]+$ ]]; then
  PCT="${ARGS[0]}"
  ARGS=("${ARGS[@]:1}")
fi
PCT="${PCT:-25}"
if [[ ! "$PCT" =~ ^(15|25|50|100)$ ]]; then
  echo "ERROR: pct must be 15|25|50|100, got: $PCT" >&2
  exit 1
fi
CELLS=("${ARGS[@]}")
[[ ${#CELLS[@]} -eq 0 ]] && CELLS=(notext loc full)

# Build comma list for launch_matrix
IFS=','; cell_csv="${CELLS[*]}"; unset IFS
WAIT_GPU="${WAIT_GPU:-0}" bash "$SCRIPT_DIR/launch_matrix.sh" \
  --pct "$PCT" --cells "$cell_csv" --serial --protocol retrain_per_granularity_bs32_pct
