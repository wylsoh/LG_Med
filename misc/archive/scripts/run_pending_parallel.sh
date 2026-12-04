#!/usr/bin/env bash
# Parallel pending queue: gran_* then hier/hiercos. Caps concurrent trainings.
set -euo pipefail
cd "$(dirname "$0")/.."
MAX_PARALLEL="${MAX_PARALLEL:-3}"
STAGGER_SEC="${STAGGER_SEC:-8}"
LOG_DIR=outputs/matrix_logs
mkdir -p "$LOG_DIR" /tmp/pending_slots
# Do not wipe slots held by a live supervisor restart; reclaim dead only.
for s in /tmp/pending_slots/slot_*; do
  [[ -e "$s" ]] || continue
  old=$(cat "$s" 2>/dev/null || true)
  if [[ -n "$old" ]] && ! kill -0 "$old" 2>/dev/null; then
    rm -f "$s"
  fi
done

count_active_trains() {
  # parent train.py processes (exclude DataLoader workers sharing cmdline by counting unique session leaders roughly)
  pgrep -af 'python -u train\.py' 2>/dev/null | awk '($3 ~ /^[0-9]+$/ || $1 ~ /^[0-9]+$/){print}' >/dev/null
  # Count processes whose PPID is not another train.py (top-level trainers)
  local n=0
  while read -r pid; do
    [[ -z "$pid" ]] && continue
    ppid=$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d ' ')
    # worker children also match; trainers are usually children of bash
    cmd=$(ps -o ppid=,cmd= -p "$pid" 2>/dev/null || true)
    pcmd=$(ps -o cmd= -p "${ppid:-1}" 2>/dev/null || true)
    if [[ "$pcmd" == *bash* || "$pcmd" == *run_granularity* || "$pcmd" == *run_hier* || "$pcmd" == *run_pending* || "$pcmd" == *nohup* || "$pcmd" == *-c* ]]; then
      n=$((n+1))
    fi
  done < <(pgrep -f 'python -u train\.py' || true)
  echo "$n"
}

# Simpler active count: unique exp_name from train cmdline
active_abbrs() {
  pgrep -af 'python -u train\.py --config' 2>/dev/null | grep -oP -- '--exp_name \K\S+' | sort -u
}

n_active() {
  active_abbrs | wc -l | tr -d ' '
}

run_cell() {
  local kind="$1" # gran|hier
  local name="$2" # notext|natqty|loc|full|hier|hiercos
  local cfg="$3"
  local abbr
  if [[ "$kind" == gran ]]; then
    abbr="gran_${name}"
  else
    abbr="$name"
  fi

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

  # If this abbr already training, skip launch
  if active_abbrs | grep -qx "$abbr"; then
    echo "[wait-existing] $abbr already training"
    while active_abbrs | grep -qx "$abbr"; do sleep 30; done
    # after train ends, still need eval — fall through only if metrics missing
    EXIST=$(ls -1dt outputs/runs/*_"${abbr}" outputs/runs/*_"${abbr}"_* 2>/dev/null | head -1 || true)
    if [[ -n "$EXIST" && -f "$EXIST/eval/metrics.json" ]]; then
      echo "[skip-after-wait] $abbr done"
      return 0
    fi
    if [[ -n "$EXIST" && -d "$EXIST/checkpoints" ]]; then
      echo "[eval-only] $abbr"
      local BEST="$EXIST/checkpoints/best.ckpt"
      [[ -f "$BEST" ]] || BEST=$(ls -1t "$EXIST"/checkpoints/epoch*.ckpt 2>/dev/null | head -1 || true)
      if [[ -n "${BEST:-}" && -f "$BEST" ]]; then
        mkdir -p "$EXIST/eval"
        python -u evaluate.py --config "$cfg" --ckpt "$BEST" 2>&1 | tee "$EXIST/eval/evaluate.log" | tee -a "$LOG_DIR/${abbr}.log"
        python3 - "$EXIST" "$abbr" "$BEST" "$cfg" <<'PY'
import json,re,sys
from datetime import datetime
from pathlib import Path
run_dir,abbr,best,cfg=sys.argv[1:5]
text=(Path(run_dir)/"eval"/"evaluate.log").read_text(encoding="utf-8",errors="replace")
m=re.search(r"\{[^{}]*'test_loss'[^{}]*'test_acc'[^{}]*'test_dice'[^{}]*'test_MIoU'[^{}]*\}", text)
metrics={}
if m:
    d=eval(m.group(0),{"__builtins__":{}})
    metrics={k:float(v) for k,v in d.items()}
out={"finished_at":datetime.now().isoformat(timespec="seconds"),"abbr":abbr,"ckpt":best,"config":cfg,"n_test":2113,"test_metrics":metrics}
path=Path(run_dir)/"eval"/"metrics.json"
path.write_text(json.dumps(out,indent=2),encoding="utf-8")
print("Wrote",path,metrics)
PY
        ln -sfn "$(realpath "$BEST")" "save_model/${abbr}_best.ckpt"
        return 0
      fi
    fi
  fi

  # Acquire concurrency slot
  while true; do
    cur=$(n_active)
    if [[ "$cur" -lt "$MAX_PARALLEL" ]]; then
      break
    fi
    echo "[slot] $abbr waiting (${cur}/${MAX_PARALLEL} active: $(active_abbrs | tr '\n' ' '))"
    sleep 30
  done

  local LOG="$LOG_DIR/${abbr}.log"
  echo "======== TRAIN $abbr ========" | tee "$LOG"
  python -u train.py --config "$cfg" --exp_name "$abbr" --no_log_val_images 2>&1 | tee -a "$LOG"

  local RUN_DIR BEST
  RUN_DIR=$(grep -oP '\[exp\] run_dir = \K.*' "$LOG" | tail -1 || true)
  BEST="$RUN_DIR/checkpoints/best.ckpt"
  if [[ ! -f "$BEST" ]]; then
    BEST=$(ls -1t "$RUN_DIR"/checkpoints/epoch*.ckpt 2>/dev/null | head -1 || true)
  fi
  if [[ -z "${BEST:-}" || ! -f "$BEST" ]]; then
    echo "ERROR: no ckpt for $abbr" >&2
    return 1
  fi
  ln -sfn "$(realpath "$BEST")" "save_model/${abbr}_best.ckpt"
  mkdir -p "$RUN_DIR/eval"
  echo "======== EVAL $abbr ========" | tee -a "$LOG"
  python -u evaluate.py --config "$cfg" --ckpt "$BEST" 2>&1 | tee "$RUN_DIR/eval/evaluate.log" | tee -a "$LOG"
  python3 - "$RUN_DIR" "$abbr" "$BEST" "$cfg" <<'PY'
import json,re,sys
from datetime import datetime
from pathlib import Path
run_dir,abbr,best,cfg=sys.argv[1:5]
text=(Path(run_dir)/"eval"/"evaluate.log").read_text(encoding="utf-8",errors="replace")
m=re.search(r"\{[^{}]*'test_loss'[^{}]*'test_acc'[^{}]*'test_dice'[^{}]*'test_MIoU'[^{}]*\}", text)
metrics={}
if m:
    d=eval(m.group(0),{"__builtins__":{}})
    metrics={k:float(v) for k,v in d.items()}
out={"finished_at":datetime.now().isoformat(timespec="seconds"),"abbr":abbr,"ckpt":best,"config":cfg,"n_test":2113,"test_metrics":metrics}
path=Path(run_dir)/"eval"/"metrics.json"
path.write_text(json.dumps(out,indent=2),encoding="utf-8")
print("Wrote",path,metrics)
PY
  echo "[done] $abbr"
}

# Launch cells as background jobs with stagger; each waits for its own slot
cells=(
  "gran notext ./config/training_gran_no_text.yaml"
  "gran natqty ./config/training_gran_natqty.yaml"
  "gran loc ./config/training_gran_loc.yaml"
  "gran full ./config/training_gran_full.yaml"
  "hier hier ./config/training_hier.yaml"
  "hier hiercos ./config/training_hier_cosine.yaml"
)

pids=()
for spec in "${cells[@]}"; do
  set -- $spec
  (
    run_cell "$1" "$2" "$3"
  ) > "$LOG_DIR/parallel_${2}.nohup" 2>&1 &
  echo $! > "$LOG_DIR/parallel_${2}.pid"
  pids+=("$!")
  echo "[launch-wrap] $2 pid $!"
  sleep "$STAGGER_SEC"
done

fail=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then fail=1; fi
done

echo "======== SUMMARY ========"
python3 - <<'PY'
import json
from pathlib import Path
rows=[]
for pat in ("*_gran_*/eval/metrics.json","*_hier/eval/metrics.json","*_hiercos/eval/metrics.json"):
  for p in sorted(Path("outputs/runs").glob(pat)):
    d=json.loads(p.read_text())
    m=d.get("test_metrics") or {}
    rows.append((d.get("abbr"), m.get("test_acc"), m.get("test_dice"), m.get("test_MIoU"), str(p.parent.parent)))
print(f"{'abbr':16s} {'Acc':>8} {'Dice':>8} {'Jac':>8}  run")
for a,acc,dice,jac,run in rows:
    if dice is None:
        print(f"{a:16s} incomplete  {run}")
    else:
        print(f"{a:16s} {acc:8.4f} {dice:8.4f} {jac:8.4f}  {run}")
PY
exit $fail
