#!/usr/bin/env bash
# Train hierarchical slot injection (± cosine). Optionally wait for GPU / gran queue.
# Usage:
#   WAIT_GPU=1 bash scripts/run_hier_experiments.sh
#   WAIT_FOR_PID=<gran_pid> WAIT_GPU=1 bash scripts/run_hier_experiments.sh
set -euo pipefail
cd "$(dirname "$0")/.."
LOG_DIR=outputs/matrix_logs
mkdir -p "$LOG_DIR" save_model

wait_pid() {
  local pid="${WAIT_FOR_PID:-}"
  if [[ -z "$pid" ]]; then return 0; fi
  echo "[wait] for PID $pid to finish..."
  while kill -0 "$pid" 2>/dev/null; do sleep 60; done
  echo "[wait] PID $pid done"
}

wait_gpu() {
  if [[ "${WAIT_GPU:-0}" != "1" ]]; then return 0; fi
  echo "[wait] GPU memory < 1000MiB ..."
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [[ "${used:-99999}" -lt 1000 ]]; then
      echo "[wait] GPU free (${used} MiB)"
      return 0
    fi
    sleep 60
  done
}

run_one() {
  local abbr="$1"
  local cfg="$2"
  local EXIST
  EXIST=$(ls -1dt outputs/runs/*_"${abbr}" outputs/runs/*_"${abbr}"_* 2>/dev/null | head -1 || true)
  if [[ -n "$EXIST" && -f "$EXIST/eval/metrics.json" ]]; then
    if python3 - "$EXIST/eval/metrics.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
sys.exit(0 if (d.get("test_metrics") or {}).get("test_dice") is not None else 1)
PY
    then
      echo "[skip] $abbr -> $EXIST"
      return 0
    fi
  fi

  wait_gpu
  local LOG="$LOG_DIR/${abbr}.log"
  echo "======== TRAIN $abbr ========" | tee "$LOG"
  python -u train.py --config "$cfg" --exp_name "$abbr" --no_log_val_images 2>&1 | tee -a "$LOG"

  local RUN_DIR BEST
  RUN_DIR=$(grep -oP '\[exp\] run_dir = \K.*' "$LOG" | tail -1 || true)
  BEST="$RUN_DIR/checkpoints/best.ckpt"
  if [[ ! -f "$BEST" ]]; then
    BEST=$(ls -1t "$RUN_DIR"/checkpoints/epoch*.ckpt 2>/dev/null | head -1 || true)
  fi
  ln -sfn "$(realpath "$BEST")" "save_model/${abbr}_best.ckpt"
  mkdir -p "$RUN_DIR/eval"
  echo "======== EVAL $abbr ========" | tee -a "$LOG"
  python -u evaluate.py --config "$cfg" --ckpt "$BEST" 2>&1 | tee "$RUN_DIR/eval/evaluate.log" | tee -a "$LOG"

  python3 - "$RUN_DIR" "$abbr" "$BEST" "$cfg" <<'PY'
import json, re, sys
from datetime import datetime
from pathlib import Path
run_dir, abbr, best, cfg = sys.argv[1:5]
text = (Path(run_dir) / "eval" / "evaluate.log").read_text(encoding="utf-8", errors="replace")
m = re.search(r"\{[^{}]*'test_loss'[^{}]*'test_acc'[^{}]*'test_dice'[^{}]*'test_MIoU'[^{}]*\}", text)
metrics = {}
if m:
    d = eval(m.group(0), {"__builtins__": {}})
    metrics = {k: float(v) for k, v in d.items()}
out = {
    "finished_at": datetime.now().isoformat(timespec="seconds"),
    "abbr": abbr,
    "ckpt": best,
    "config": cfg,
    "n_test": 2113,
    "test_metrics": metrics,
}
path = Path(run_dir) / "eval" / "metrics.json"
path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("Wrote", path, metrics)
PY
  echo "[done] $abbr"
}

wait_pid
run_one hier ./config/training_hier.yaml
run_one hiercos ./config/training_hier_cosine.yaml
echo "Hier experiments finished."
