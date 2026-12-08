#!/usr/bin/env bash
# After pct10 improvements finish: retrain gran_loc + stage4 @ 15%.
set -euo pipefail
cd /root/LG_Med
# shellcheck source=scripts/_common.sh
source scripts/_common.sh
lg_med_cd_root
LOG="$LOG_DIR/pct15_loc_stage4_queue.nohup"
mkdir -p "$LOG_DIR" experiments/table4_pct

echo "[queue] waiting for pct10 improvements lock/train to finish $(date -Iseconds)" | tee -a "$LOG"

# Wait until no gran_*pct10 / launch_matrix pct10 / active train for those abbrs
while true; do
  if [[ -f "$LOG_DIR/gran_loc_pct10.lock" || -f "$LOG_DIR/gran_full_pct10.lock" ]]; then
    sleep 30; continue
  fi
  if pgrep -f 'train\.py.*(gran_loc_pct10|gran_full_pct10)' >/dev/null 2>&1; then
    sleep 30; continue
  fi
  if pgrep -f 'launch_matrix\.sh --pct 10' >/dev/null 2>&1; then
    sleep 30; continue
  fi
  # also wait if pct10_improvements wrapper still running
  if pgrep -f 'pct10 improvements loc\+full' >/dev/null 2>&1; then
    sleep 30
    continue
  fi
  break
done

echo "[queue] GPU free check; starting pct15 loc+stage4 $(date -Iseconds)" | tee -a "$LOG"
lg_med_wait_gpu_idle || true

# Fresh abbrs so old metrics don't skip loc
bash scripts/launch_matrix.sh --serial --protocol pct15_loc_stage4_rerun \
  --jobs "gran_loc_pct15_rerun|./config/training_gran_loc.yaml|15,stage4_pct15_rerun|./config/training_stage4.yaml|15" \
  2>&1 | tee -a "$LOG"

# Dice reported as % in markdown summaries
python3 scripts/write_pct_summaries.py --which all

echo "[done] pct15 loc+stage4 $(date -Iseconds)" | tee -a "$LOG"
