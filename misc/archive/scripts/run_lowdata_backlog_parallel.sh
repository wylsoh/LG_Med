#!/usr/bin/env bash
# Launch all missing low-data (pct25/50) train+eval jobs, scheduled by free VRAM + disk.
# Usage: bash scripts/run_lowdata_backlog_parallel.sh
# Env: MEM_PER_JOB_MIB=10000 MAX_PARALLEL=4 DISK_MIN_GIB=2
set -euo pipefail
cd "$(dirname "$0")/.."
LOG_DIR=outputs/matrix_logs
mkdir -p "$LOG_DIR" save_model
MEM_PER_JOB_MIB="${MEM_PER_JOB_MIB:-10000}"
MAX_PARALLEL="${MAX_PARALLEL:-4}"
DISK_MIN_GIB="${DISK_MIN_GIB:-2}"
SUBSET_SEED="${SUBSET_SEED:-42}"

# abbr|config|pct
JOBS=(
  # Wave2 + curves
  "stage4_pct25|./config/training_stage4.yaml|25"
  "gran_notext_pct50|./config/training_gran_no_text.yaml|50"
  "gran_loc_pct50|./config/training_gran_loc.yaml|50"
  "gran_full_pct50|./config/training_gran_full.yaml|50"
  # gran leave-one-out / slots @25
  "gran_nature_pct25|./config/training_gran_nature.yaml|25"
  "gran_quantity_pct25|./config/training_gran_quantity.yaml|25"
  "gran_natqty_pct25|./config/training_gran_natqty.yaml|25"
  "gran_natloc_pct25|./config/training_gran_natloc.yaml|25"
  "gran_qtyloc_pct25|./config/training_gran_qtyloc.yaml|25"
  # prompt variants @25
  "sized_pct25|./config/training_sized.yaml|25"
  "sized_ext_pct25|./config/training_sized_ext.yaml|25"
  "zone_fields_pct25|./config/training_zone_fields.yaml|25"
  "zone_bands_pct25|./config/training_zone_bands.yaml|25"
  "zone_grid_pct25|./config/training_zone_grid.yaml|25"
  "zone_bands_gt_pct25|./config/training_zone_bands_from_gt.yaml|25"
  # crop v2 @25
  "crop_ft_v2_pct25|./config/training_crop_ft.yaml|25"
  "crop_swap_v2_pct25|./config/training_crop_swap.yaml|25"
  # hier family @25
  "hier_pct25|./config/training_hier.yaml|25"
  "hierfull_pct25|./config/training_hier_full.yaml|25"
  "hierpyr_pct25|./config/training_hier_pyramid.yaml|25"
  "hiercos_pct25|./config/training_hier_cosine.yaml|25"
)

gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }
disk_free_gib() { df -BG /root/autodl-tmp | awk 'NR==2{gsub(/G/,"",$4); print $4}'; }

has_metrics() {
  local abbr="$1" f
  f=$(ls -1dt outputs/runs/*_"${abbr}"/eval/metrics.json outputs/runs/*_"${abbr}"_*/eval/metrics.json 2>/dev/null | head -1 || true)
  [[ -n "$f" ]] || return 1
  python3 - "$f" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
sys.exit(0 if (d.get("test_metrics") or {}).get("test_dice") is not None else 1)
PY
}

prune_epochs() {
  local abbr="$1" run
  run=$(ls -1dt outputs/runs/*_"${abbr}" outputs/runs/*_"${abbr}"_* 2>/dev/null | head -1 || true)
  [[ -n "$run" && -d "$run/checkpoints" ]] || return 0
  python3 - "$run" <<'PY'
from pathlib import Path
import sys
ckpt=Path(sys.argv[1])/"checkpoints"
best=ckpt/"best.ckpt"
best_real=best.resolve() if best.exists() else None
for e in ckpt.glob("epoch*.ckpt"):
    if best_real and e.resolve()==best_real:
        continue
    e.unlink(missing_ok=True)
print("pruned", ckpt)
PY
}

active_locks() {
  local n=0 lock pid
  for lock in "$LOG_DIR"/*_pct*.lock "$LOG_DIR"/stage4_pct25.lock "$LOG_DIR"/crop_*_pct25.lock "$LOG_DIR"/sized*_pct25.lock "$LOG_DIR"/zone*_pct25.lock "$LOG_DIR"/hier*_pct25.lock; do
    [[ -f "$lock" ]] || continue
    pid=$(awk -F= '/^pid=/{print $2}' "$lock" 2>/dev/null | head -1 || true)
    if [[ -n "${pid:-}" ]] && kill -0 "$pid" 2>/dev/null; then
      n=$((n+1))
    elif [[ -z "${pid:-}" ]]; then
      n=$((n+1))
    else
      rm -f "$lock"
    fi
  done
  # also count live train without lock
  echo "$n"
}

run_one() {
  local abbr="$1" cfg="$2" pct="$3"
  local lock="$LOG_DIR/${abbr}.lock" log="$LOG_DIR/${abbr}.log"
  echo "pid=${BASHPID:-$$}" > "$lock"
  echo "abbr=$abbr" >> "$lock"
  echo "started=$(date -Iseconds)" >> "$lock"
  trap '''rm -f "$lock"''' EXIT
  echo "======== TRAIN $abbr $(date -Iseconds) ========" | tee "$log"
  python -u train.py --config "$cfg" --exp_name "$abbr" \
    --train_data_pct "$pct" --subset_seed "$SUBSET_SEED" --no_log_val_images \
    2>&1 | tee -a "$log"
  local run_dir best
  run_dir=$(ls -1dt outputs/runs/*_"${abbr}" outputs/runs/*_"${abbr}"_* 2>/dev/null | head -1 || true)
  if [[ -z "$run_dir" ]]; then
    best_line=$(grep -oP '\[exp\] best = \K.*' "$log" | tail -1 || true)
    [[ -n "$best_line" ]] && run_dir=$(dirname "$(dirname "$best_line")")
  fi
  best="$run_dir/checkpoints/best.ckpt"
  [[ -f "$best" ]] || best=$(ls -1t "$run_dir"/checkpoints/epoch*.ckpt 2>/dev/null | head -1 || true)
  ln -sfn "$(realpath "$best")" "save_model/${abbr}_best.ckpt"
  mkdir -p "$run_dir/eval"
  echo "======== EVAL $abbr ========" | tee -a "$log"
  python -u evaluate.py --config "$cfg" --ckpt "$best" 2>&1 | tee "$run_dir/eval/evaluate.log" | tee -a "$log"
  python3 - "$run_dir" "$abbr" "$pct" "$best" "$cfg" <<'PY'
import json, re, sys
from datetime import datetime
from pathlib import Path
run_dir, abbr, pct, best, cfg = sys.argv[1:6]
text = (Path(run_dir)/"eval"/"evaluate.log").read_text(errors="replace")
m = re.search(r"\{[^{}]*'test_loss'[^{}]*'test_acc'[^{}]*'test_dice'[^{}]*'test_MIoU'[^{}]*\}", text)
metrics = {k: float(v) for k, v in eval(m.group(0), {"__builtins__": {}}).items()} if m else {}
out = {
  "finished_at": datetime.now().isoformat(timespec="seconds"),
  "abbr": abbr,
  "train_data_pct": int(pct),
  "subset_seed": 42,
  "ckpt": best,
  "config": cfg,
  "n_test": 2113,
  "test_metrics": metrics,
  "protocol": "lowdata_backlog_parallel",
}
(Path(run_dir)/"eval"/"metrics.json").write_text(json.dumps(out, indent=2))
print("Wrote", Path(run_dir)/"eval"/"metrics.json", metrics)
PY
  prune_epochs "$abbr"
  rm -f "$lock"
  echo "[done] $abbr $(date -Iseconds)" | tee -a "$log"
}

echo "[backlog] start $(date -Iseconds) mem/job=$MEM_PER_JOB_MIB max=$MAX_PARALLEL"

declare -a PIDS=()
declare -a ABBRS=()

for spec in "${JOBS[@]}"; do
  IFS='|' read -r abbr cfg pct <<<"$spec"
  if [[ ! -f "$cfg" ]]; then
    echo "[skip] missing config $cfg"
    continue
  fi
  if has_metrics "$abbr"; then
    echo "[skip] $abbr has metrics"
    continue
  fi
  if [[ -f "$LOG_DIR/${abbr}.lock" ]]; then
    echo "[skip] $abbr locked"
    continue
  fi
  if pgrep -af "train.py .*--exp_name ${abbr}( |$)" >/dev/null 2>&1; then
    echo "[skip] $abbr train live"
    continue
  fi

  while true; do
    free=$(gpu_free)
    disk=$(disk_free_gib)
    n=$(active_locks)
    # also count live train.py masters roughly
    live=$(pgrep -af 'python -u train.py' | grep -v grep | awk '!/ --exp_name /{next} {print}' | wc -l || true)
    # simpler: count unique exp_name train masters on GPU
    live=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
    if [[ "$n" -lt "$MAX_PARALLEL" && "$live" -lt "$MAX_PARALLEL" && "$free" -ge "$MEM_PER_JOB_MIB" && "$disk" -ge "$DISK_MIN_GIB" ]]; then
      break
    fi
    echo "[wait] free=${free}MiB disk=${disk}G locks=$n gpu_apps=$live — sleep 40s"
    sleep 40
  done

  echo "[launch] $abbr pct=$pct (free=$(gpu_free)MiB disk=$(disk_free_gib)G)"
  (
    run_one "$abbr" "$cfg" "$pct"
  ) > "$LOG_DIR/${abbr}_backlog.nohup" 2>&1 &
  PIDS+=("$!")
  ABBRS+=("$abbr")
  sleep 25
done

echo "[backlog] launched ${#PIDS[@]} jobs: ${ABBRS[*]:-none}"
fail=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then
    echo "[ok] ${ABBRS[$i]}"
  else
    echo "[fail] ${ABBRS[$i]}"
    fail=1
  fi
done

# CXAS postprocess when GPU quieter
echo "[backlog] CXAS lung gate on pct25 anchors"
for pair in "save_model/base_pct25_best.ckpt:config/training.yaml:base_pct25" \
            "save_model/rich_pct25_best.ckpt:config/training_rich.yaml:rich_pct25" \
            "save_model/gran_loc_pct25_best.ckpt:config/training_gran_loc.yaml:gran_loc_pct25" \
            "save_model/gran_notext_pct25_best.ckpt:config/training_gran_no_text.yaml:gran_notext_pct25"; do
  IFS=: read -r ckpt cfg tag <<<"$pair"
  [[ -e "$ckpt" || -L "$ckpt" ]] || continue
  # resolve symlink target existence
  [[ -f "$ckpt" ]] || continue
  out="outputs/samples/cxas_lung_gate/$tag/metrics.json"
  if [[ -f "$out" ]]; then
    echo "[skip-cxas] $tag"
    continue
  fi
  while [[ "$(gpu_free)" -lt 4000 ]]; do echo "[wait-cxas] free=$(gpu_free)"; sleep 30; done
  python -u scripts/eval_cxas_lung_gate.py --ckpt "$ckpt" --config "$cfg" --tag "$tag" \
    > "$LOG_DIR/cxas_gate_${tag}.log" 2>&1 || true
done

echo "[backlog] ALL_DONE $(date -Iseconds) fail=$fail"
exit "$fail"
