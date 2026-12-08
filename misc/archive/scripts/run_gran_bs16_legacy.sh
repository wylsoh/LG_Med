#!/usr/bin/env bash
# Table-3 style gran retrain with legacy 他服 params: bs=16, lr=3e-4 (training.yaml).
# Uses existing training.yaml + CSV CLI overrides — no new YAML copies.
# Usage: bash scripts/run_gran_bs16_legacy.sh
# Waits for free VRAM so it does not fight pct15.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/_common.sh
source "$(dirname "$0")/_common.sh"
mkdir -p "$LOG_DIR" save_model data/qata_prompt_granularity
python3 scripts/generate_granularity_csvs.py >/dev/null

MEM_PER_JOB_MIB="${MEM_PER_JOB_MIB:-7000}"
MAX_PARALLEL="${MAX_PARALLEL:-4}"
CFG=./config/training.yaml
PROTOCOL=gran_table3_bs16_legacy

JOBS=(
  "gran_notext_bs16|./data/qata_prompt_granularity/train_no_text.csv|./data/qata_prompt_granularity/test_no_text.csv"
  "gran_natqty_bs16|./data/qata_prompt_granularity/train_nature_quantity.csv|./data/qata_prompt_granularity/test_nature_quantity.csv"
  "gran_loc_bs16|./data/qata_prompt_granularity/train_location.csv|./data/qata_prompt_granularity/test_location.csv"
  "gran_full_bs16|./data/qata_prompt_granularity/train_full.csv|./data/qata_prompt_granularity/test_full.csv"
)

run_one() {
  local abbr="$1" train_csv="$2" test_csv="$3"
  local lock="$LOG_DIR/${abbr}.lock" log="$LOG_DIR/${abbr}.log"
  if lg_med_has_metrics "$abbr"; then
    echo "[skip] $abbr"
    return 0
  fi
  echo "pid=${BASHPID:-$$}" > "$lock"
  echo "abbr=$abbr" >> "$lock"
  trap 'rm -f "'"$lock"'"' EXIT

  echo "======== TRAIN $abbr bs=16 $(date -Iseconds) ========" | tee "$log"
  python -u train.py --config "$CFG" --exp_name "$abbr" \
    --train_csv "$train_csv" --test_csv "$test_csv" \
    --train_batch_size 16 --train_data_pct 100 --subset_seed 42 \
    --no_log_val_images \
    2>&1 | tee -a "$log"

  local run_dir best
  run_dir=$(lg_med_resolve_run "$abbr" "$log" || true)
  best=$(lg_med_best_ckpt "$run_dir" || true)
  ln -sfn "$(realpath "$best")" "save_model/${abbr}_best.ckpt"
  mkdir -p "$run_dir/eval"
  echo "======== EVAL $abbr ========" | tee -a "$log"
  python -u evaluate.py --config "$CFG" --ckpt "$best" --test_csv "$test_csv" \
    2>&1 | tee "$run_dir/eval/evaluate.log" | tee -a "$log"
  lg_med_write_metrics "$run_dir" "$abbr" "$best" "$CFG" 100 "$PROTOCOL"
  lg_med_prune_epochs "$abbr"
  echo "[done] $abbr $(date -Iseconds)" | tee -a "$log"
}

echo "[gran_bs16] start $(date -Iseconds) (legacy bs16 vs prior bs32 gran)"
declare -a PIDS=() ABBRS=()
for spec in "${JOBS[@]}"; do
  IFS='|' read -r abbr train_csv test_csv <<<"$spec"
  if lg_med_has_metrics "$abbr"; then echo "[skip] $abbr"; continue; fi
  if [[ -f "$LOG_DIR/${abbr}.lock" ]]; then echo "[skip] locked $abbr"; continue; fi
  lg_med_wait_slot "*_bs16.lock"
  echo "[launch] $abbr free=$(lg_med_gpu_free)MiB"
  ( run_one "$abbr" "$train_csv" "$test_csv" ) > "$LOG_DIR/${abbr}_launch.nohup" 2>&1 &
  PIDS+=("$!"); ABBRS+=("$abbr")
  sleep 20
done
fail=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" && echo "[ok] ${ABBRS[$i]}" || { echo "[fail] ${ABBRS[$i]}"; fail=1; }
done
echo "======== BS16 vs paper / prior bs32 ========"
python3 - <<'PY'
import json
from pathlib import Path
paper = {"gran_notext_bs16": 0.8414, "gran_natqty_bs16": 0.8557, "gran_loc_bs16": 0.8981, "gran_full_bs16": 0.8978}
bs32 = {"gran_notext_bs16": 0.8756, "gran_natqty_bs16": 0.8820, "gran_loc_bs16": 0.9092, "gran_full_bs16": 0.9085}
print(f"{'abbr':22s} {'Dice':>7} {'paper':>7} {'Δp':>7} {'bs32':>7} {'Δ32':>7}")
for p in sorted(Path("outputs/runs").glob("*_bs16*/eval/metrics.json")):
    d = json.loads(p.read_text()); m = d.get("test_metrics") or {}
    a = d.get("abbr") or ""
    if m.get("test_dice") is None: continue
    dice = m["test_dice"]
    pp, b32 = paper.get(a), bs32.get(a)
    dp = f"{dice-pp:+.4f}" if pp else "—"
    d32 = f"{dice-b32:+.4f}" if b32 else "—"
    print(f"{a:22s} {dice:7.4f} {pp or 0:7.4f} {dp:>7} {b32 or 0:7.4f} {d32:>7}")
PY
exit "$fail"
