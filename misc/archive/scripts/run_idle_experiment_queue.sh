#!/usr/bin/env bash
# Serial experiment queue that NEVER overlaps with train.py on GPU.
# Starts only when GPU has no training process and mem is mostly free.
#
# Queue (skip-if-metrics):
#   1) slot_precision frozen eval
#   2) gran_nature retrain+eval
#   3) gran_quantity retrain+eval
#   4) sized_ext retrain+eval (cm + diffuse extent phrases)
#   5) crop_ft  (instance crops, freeze backbone, init base_pct100)
#   6) crop_swap (crops + region swap, freeze backbone)
set -euo pipefail
cd "$(dirname "$0")/.."

LOG_DIR=outputs/matrix_logs
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/idle_queue.log"
MEM_LT="${MEM_LT:-3000}"

log() { echo "[idle_queue $(date -Iseconds)] $*" | tee -a "$LOG"; }

gpu_train_count() {
  # PIDs on GPU whose cmdline is train.py
  local pids
  pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' || true)
  local n=0
  for pid in $pids; do
    [[ -z "$pid" ]] && continue
    if tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null | grep -q 'train\.py'; then
      n=$((n + 1))
    fi
  done
  echo "$n"
}

gpu_mem() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '
}

wait_idle() {
  log "waiting for idle GPU (0 train.py on GPU AND mem < ${MEM_LT} MiB) ..."
  while true; do
    local nt mem
    nt=$(gpu_train_count)
    mem=$(gpu_mem)
    if [[ "$nt" -eq 0 && "${mem:-99999}" -lt "$MEM_LT" ]]; then
      log "GPU idle (trains=$nt mem=${mem}MiB)"
      return 0
    fi
    sleep 90
  done
}

# --- prepare CSVs (CPU) ---
python3 scripts/generate_granularity_csvs.py \
  --variants nature,quantity,nature_quantity,location,nature_location,quantity_location,full,no_text \
  >>"$LOG" 2>&1

wait_idle

# 1) slot precision (frozen)
if [[ ! -f outputs/samples/slot_precision/gran_full_best/metrics.json ]] \
   && [[ ! -f outputs/samples/slot_precision/*/metrics.json ]]; then
  log "START slot_precision"
  python -u scripts/eval_slot_precision.py \
    --config ./config/training_gran_full.yaml \
    --ckpt ./save_model/gran_full_best.ckpt \
    --out-dir ./outputs/samples/slot_precision \
    2>&1 | tee -a "$LOG" || log "slot_precision exit=$?"
else
  log "SKIP slot_precision (metrics exist)"
fi

wait_idle

# 2-3) single-slot retrains (skip if done)
log "START gran nature+quantity (skip-if-done)"
WAIT_GPU=1 bash scripts/run_granularity_retrain.sh nature quantity 2>&1 | tee -a "$LOG"

wait_idle

# 4) sized_ext (plan A: cm + extent) — needs CSVs from generate_training_prompts
EXIST=$(ls -1dt outputs/runs/*_sized_ext outputs/runs/*_sized_ext_* 2>/dev/null | head -1 || true)
if [[ -n "${EXIST:-}" && -f "$EXIST/eval/metrics.json" ]]; then
  log "SKIP sized_ext -> $EXIST"
else
  if [[ ! -f data/qata_prompt_enriched/train_sized_ext.csv ]]; then
    log "WAIT sized_ext CSVs (run generate + export first)"
    while [[ ! -f data/qata_prompt_enriched/train_sized_ext.csv ]]; do sleep 60; done
  fi
  log "START sized_ext train+eval"
  python -u train.py --config ./config/training_sized_ext.yaml --exp_name sized_ext --no_log_val_images \
    2>&1 | tee "$LOG_DIR/sized_ext_train.log" | tee -a "$LOG"
  RUN_DIR=$(grep -oP '\[exp\] run_dir = \K.*' "$LOG_DIR/sized_ext_train.log" | tail -1)
  BEST="$RUN_DIR/checkpoints/best.ckpt"
  [[ -f "$BEST" ]] || BEST=$(ls -1t "$RUN_DIR"/checkpoints/epoch*.ckpt | head -1)
  ln -sfn "$(realpath "$BEST")" save_model/sized_ext_best.ckpt
  mkdir -p "$RUN_DIR/eval"
  python -u evaluate.py --config ./config/training_sized_ext.yaml --ckpt "$BEST" \
    2>&1 | tee "$RUN_DIR/eval/evaluate.log" | tee -a "$LOG"
  python3 - "$RUN_DIR" "$BEST" <<'PY'
import json,re,sys
from datetime import datetime
from pathlib import Path
run_dir,best=sys.argv[1:3]
text=(Path(run_dir)/"eval"/"evaluate.log").read_text(errors="replace")
m=re.search(r"\{[^{}]*'test_loss'[^{}]*'test_acc'[^{}]*'test_dice'[^{}]*'test_MIoU'[^{}]*\}", text)
metrics={}
if m:
  d=eval(m.group(0),{"__builtins__":{}})
  metrics={k:float(v) for k,v in d.items()}
out={"finished_at":datetime.now().isoformat(timespec="seconds"),"abbr":"sized_ext","ckpt":best,
     "config":"./config/training_sized_ext.yaml","n_test":2113,"test_metrics":metrics,
     "note":"plan A: cm for compact + extent phrase for diffuse"}
Path(run_dir,"eval","metrics.json").write_text(json.dumps(out,indent=2))
print("Wrote",metrics)
PY
fi

run_train_eval() {
  local abbr="$1"
  local cfg="$2"
  local note="$3"
  local EXIST
  EXIST=$(ls -1dt outputs/runs/*_"${abbr}" outputs/runs/*_"${abbr}"_* 2>/dev/null | head -1 || true)
  if [[ -n "${EXIST:-}" && -f "$EXIST/eval/metrics.json" ]]; then
    log "SKIP $abbr -> $EXIST"
    return 0
  fi
  wait_idle
  log "START $abbr"
  python -u train.py --config "$cfg" --exp_name "$abbr" --no_log_val_images \
    2>&1 | tee "$LOG_DIR/${abbr}_train.log" | tee -a "$LOG"
  local RUN_DIR BEST
  RUN_DIR=$(grep -oP '\[exp\] run_dir = \K.*' "$LOG_DIR/${abbr}_train.log" | tail -1)
  BEST="$RUN_DIR/checkpoints/best.ckpt"
  [[ -f "$BEST" ]] || BEST=$(ls -1t "$RUN_DIR"/checkpoints/epoch*.ckpt | head -1)
  ln -sfn "$(realpath "$BEST")" "save_model/${abbr}_best.ckpt"
  mkdir -p "$RUN_DIR/eval"
  python -u evaluate.py --config "$cfg" --ckpt "$BEST" \
    2>&1 | tee "$RUN_DIR/eval/evaluate.log" | tee -a "$LOG"
  python3 - "$RUN_DIR" "$BEST" "$abbr" "$cfg" "$note" <<'PY'
import json,re,sys
from datetime import datetime
from pathlib import Path
run_dir,best,abbr,cfg,note=sys.argv[1:6]
text=(Path(run_dir)/"eval"/"evaluate.log").read_text(errors="replace")
m=re.search(r"\{[^{}]*'test_loss'[^{}]*'test_acc'[^{}]*'test_dice'[^{}]*'test_MIoU'[^{}]*\}", text)
metrics={}
if m:
  d=eval(m.group(0),{"__builtins__":{}})
  metrics={k:float(v) for k,v in d.items()}
out={"finished_at":datetime.now().isoformat(timespec="seconds"),"abbr":abbr,"ckpt":best,
     "config":cfg,"n_test":2113,"test_metrics":metrics,"note":note}
Path(run_dir,"eval","metrics.json").write_text(json.dumps(out,indent=2))
print("Wrote",metrics)
PY
}

# 5-6) instance crop fine-tunes (full-image test)
run_train_eval crop_ft ./config/training_crop_ft.yaml \
  "instance crops + freeze backbone; init base_pct100; full-image test"
run_train_eval crop_swap ./config/training_crop_swap.yaml \
  "crop + region-swap p=0.35 + freeze backbone; init base_pct100; full-image test"

log "DONE queue"
