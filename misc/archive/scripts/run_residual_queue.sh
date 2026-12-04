#!/usr/bin/env bash
# Residual experiments after current GPU jobs finish.
# Skip-if-metrics. Does NOT start while train.py is on GPU.
#
# Ensures:
#   1) crop_ft evaluate (train already done)
#   2) gran_quantity / gran_natloc metrics (if train finished without eval)
#   3) gran_qtyloc train+eval (leave-one-out G23)
set -euo pipefail
cd "$(dirname "$0")/.."

LOG_DIR=outputs/matrix_logs
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/residual_queue.log"
MEM_LT="${MEM_LT:-3000}"

log() { echo "[residual $(date -Iseconds)] $*" | tee -a "$LOG"; }

gpu_train_count() {
  local pids n=0
  pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' || true)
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
  log "waiting idle (0 train.py AND mem < ${MEM_LT} MiB) ..."
  while true; do
    local nt mem
    nt=$(gpu_train_count)
    mem=$(gpu_mem)
    if [[ "$nt" -eq 0 && "${mem:-99999}" -lt "$MEM_LT" ]]; then
      log "GPU idle trains=$nt mem=${mem}MiB"
      return 0
    fi
    sleep 90
  done
}

has_metrics() {
  local abbr="$1"
  local p
  p=$(ls -1dt outputs/runs/*_"${abbr}"*/eval/metrics.json outputs/runs/*"${abbr}"*/eval/metrics.json 2>/dev/null | head -1 || true)
  [[ -n "${p:-}" && -f "$p" ]] || return 1
  python3 - "$p" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
tm=d.get("test_metrics") or {}
sys.exit(0 if tm.get("test_dice") is not None else 1)
PY
}

eval_existing() {
  local abbr="$1"
  local cfg="$2"
  local note="$3"
  if has_metrics "$abbr"; then
    log "SKIP eval $abbr (metrics exist)"
    return 0
  fi
  local RUN_DIR BEST
  RUN_DIR=$(ls -1dt outputs/runs/*_"${abbr}"* 2>/dev/null | head -1 || true)
  if [[ -z "${RUN_DIR:-}" || ! -d "$RUN_DIR" ]]; then
    log "NO run dir for $abbr"
    return 1
  fi
  BEST="$RUN_DIR/checkpoints/best.ckpt"
  [[ -f "$BEST" ]] || BEST=$(ls -1t "$RUN_DIR"/checkpoints/epoch*.ckpt 2>/dev/null | head -1 || true)
  if [[ -z "${BEST:-}" || ! -f "$BEST" ]]; then
    log "NO ckpt for $abbr in $RUN_DIR"
    return 1
  fi
  wait_idle
  log "EVAL $abbr ckpt=$BEST"
  mkdir -p "$RUN_DIR/eval"
  ln -sfn "$(realpath "$BEST")" "save_model/${abbr}_best.ckpt"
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

# --- wait for currently running trains to clear, then fill gaps ---
wait_idle

eval_existing crop_ft ./config/training_crop_ft.yaml \
  "instance crops + freeze backbone; full-image test"
eval_existing gran_quantity ./config/training_gran_quantity.yaml \
  "quantity-only retrain (slot precision ladder)"
eval_existing gran_natloc ./config/training_gran_natloc.yaml \
  "nature+location leave-one-out (G13)"

# qtyloc: may already be started by leave-one-out queue; skip-if-metrics
if has_metrics gran_qtyloc; then
  log "SKIP gran_qtyloc"
else
  # if another process is already training qtyloc, wait for it
  if pgrep -af 'exp_name gran_qtyloc' | grep train.py | grep -v grep >/dev/null; then
    log "gran_qtyloc already training — wait for metrics"
    while ! has_metrics gran_qtyloc; do sleep 120; done
  else
    wait_idle
    log "START gran_qtyloc"
    WAIT_GPU=0 bash scripts/run_granularity_retrain.sh qtyloc 2>&1 | tee -a "$LOG"
  fi
fi

log "DONE residual queue"
log "summary:"
python3 - <<'PY' | tee -a "$LOG"
import json
from pathlib import Path
for abbr in ["gran_nature","gran_quantity","gran_natloc","gran_qtyloc","sized_ext","crop_ft","crop_swap","hierfull","hierpyr"]:
    paths=sorted(Path("outputs/runs").glob(f"*{abbr}*/eval/metrics.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not paths:
        print(f"  {abbr}: MISSING")
        continue
    d=json.loads(paths[0].read_text())
    tm=d.get("test_metrics") or {}
    print(f"  {abbr}: dice={tm.get('test_dice')}")
PY
