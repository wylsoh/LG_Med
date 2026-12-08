#!/usr/bin/env bash
# Reproduce LanGuide Table 4 data-amount ablations on current QaTa-COV19-v2.
# Protocol: original prompt · subset after 80/20 · seed=42 · bs=32 · val/test fixed.
# Paper Ours Dice: 10%→0.8312 15%→0.8503 25%→0.8638 50%→0.8821 100%→0.8978
#
# Usage:
#   WAIT_FOR_PID=<pid> bash scripts/run_table4_pct_verify.sh          # after a running job
#   bash scripts/run_table4_pct_verify.sh                              # start now
#   PCTS="15 25 50" bash scripts/run_table4_pct_verify.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/_common.sh
source "$SCRIPT_DIR/_common.sh"
lg_med_cd_root
mkdir -p "$LOG_DIR" save_model

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
SUBSET_SEED="${SUBSET_SEED:-42}"
BS="${BS:-32}"
CFG="${CFG:-./config/training.yaml}"
PROTOCOL="${PROTOCOL:-table4_newdata_bs32}"
# 100% already launched as base_verify_newdata; default remaining Table-4 ratios
PCTS="${PCTS:-10 15 25 50}"
WAIT_FOR_PID="${WAIT_FOR_PID:-}"
MASTER_LOG="$LOG_DIR/table4_pct_verify.nohup"

log() { echo "[table4] $*$(date -Iseconds)" | tee -a "$MASTER_LOG"; }

if [[ -n "$WAIT_FOR_PID" ]]; then
  log "wait pid=$WAIT_FOR_PID "
  while kill -0 "$WAIT_FOR_PID" 2>/dev/null; do sleep 60; done
  log "pid $WAIT_FOR_PID exited "
fi

# Also wait until GPU is mostly free (prior job children may linger briefly)
export WAIT_GPU=1
lg_med_wait_gpu_idle

run_one() {
  local pct="$1"
  local abbr="base_t4_pct${pct}"
  local log="$LOG_DIR/${abbr}.log"

  if lg_med_has_metrics "$abbr"; then
    log "skip $abbr (metrics exist) "
    return 0
  fi

  lg_med_wait_gpu_idle
  disk=$(lg_med_disk_free_gib || echo 0)
  if [[ "${disk:-0}" -lt 2 ]]; then
    echo "ERROR: disk ${disk}G < 2G on $DISK_PATH" >&2
    return 1
  fi

  log "TRAIN $abbr pct=$pct bs=$BS "
  python -u train.py --config "$CFG" --exp_name "$abbr" \
    --train_data_pct "$pct" --subset_seed "$SUBSET_SEED" \
    --train_batch_size "$BS" --no_log_val_images \
    2>&1 | tee "$log"

  local run_dir best
  run_dir=$(lg_med_resolve_run "$abbr" "$log" || true)
  if [[ -z "${run_dir:-}" || ! -d "$run_dir" ]]; then
    echo "ERROR: no run_dir for $abbr" >&2
    return 1
  fi
  best=$(lg_med_best_ckpt "$run_dir" || true)
  if [[ -z "${best:-}" || ! -f "$best" ]]; then
    echo "ERROR: no ckpt for $abbr in $run_dir" >&2
    return 1
  fi
  ln -sfn "$(realpath "$best")" "save_model/${abbr}_best.ckpt"

  log "EVAL $abbr "
  mkdir -p "$run_dir/eval"
  python -u evaluate.py --config "$CFG" --ckpt "$best" \
    2>&1 | tee "$run_dir/eval/evaluate.log" | tee -a "$log"
  lg_med_write_metrics "$run_dir" "$abbr" "$best" "$CFG" "$pct" "$PROTOCOL"
  lg_med_prune_epochs "$abbr"
  log "done $abbr "
}

log "queue PCTS=[$PCTS] seed=$SUBSET_SEED bs=$BS "
fail=0
for pct in $PCTS; do
  run_one "$pct" || fail=1
done
log "all finished fail=$fail "
exit "$fail"
