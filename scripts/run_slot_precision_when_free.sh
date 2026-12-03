#!/usr/bin/env bash
# Queue slot-precision verification until GPU mem is free enough for a frozen eval.
# Usage:
#   bash scripts/run_slot_precision_when_free.sh
#   MEM_LT=8000 CKPT=./save_model/gran_full_best.ckpt bash scripts/run_slot_precision_when_free.sh
set -euo pipefail
cd "$(dirname "$0")/.."

MEM_LT="${MEM_LT:-10000}"
CKPT="${CKPT:-./save_model/gran_full_best.ckpt}"
CFG="${CFG:-./config/training_gran_full.yaml}"
OUT="${OUT:-./outputs/samples/slot_precision}"
LOG_DIR=outputs/matrix_logs
mkdir -p "$LOG_DIR" "$OUT"

# Prefer a real gran_full best if symlink missing
if [[ ! -f "$CKPT" ]]; then
  ALT=$(ls -1t outputs/runs/*gran_full*/checkpoints/best.ckpt 2>/dev/null | head -1 || true)
  if [[ -n "${ALT:-}" ]]; then
    CKPT="$ALT"
  fi
fi

echo "[slot_precision] wait until GPU mem < ${MEM_LT} MiB; ckpt=$CKPT"
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  # also skip if a train.py is holding the GPU hard and mem still high
  if [[ "${used:-99999}" -lt "$MEM_LT" ]]; then
    echo "[slot_precision] GPU ok (${used} MiB) — start $(date -Iseconds)"
    break
  fi
  sleep 60
done

LOG="$LOG_DIR/slot_precision.log"
python -u scripts/eval_slot_precision.py \
  --config "$CFG" \
  --ckpt "$CKPT" \
  --out-dir "$OUT" \
  2>&1 | tee "$LOG"

echo "[slot_precision] done $(date -Iseconds) — see $OUT/*/metrics.json"
