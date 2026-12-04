#!/usr/bin/env bash
# Parallel gran@pct — thin wrapper around launch_matrix.sh
# Usage: bash scripts/run_gran_pct_parallel.sh 25 notext loc full
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PCT=""
ARGS=("$@")
if [[ ${#ARGS[@]} -gt 0 && "${ARGS[0]}" =~ ^[0-9]+$ ]]; then
  PCT="${ARGS[0]}"
  ARGS=("${ARGS[@]:1}")
fi
PCT="${PCT:-25}"
CELLS=("${ARGS[@]}")
[[ ${#CELLS[@]} -eq 0 ]] && CELLS=(notext loc full)
IFS=','; cell_csv="${CELLS[*]}"; unset IFS
exec bash "$SCRIPT_DIR/launch_matrix.sh" --pct "$PCT" --cells "$cell_csv" --parallel
