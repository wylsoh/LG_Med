#!/usr/bin/env bash
# Unified VRAM-aware train/eval launcher.
#
# Usage:
#   bash scripts/launch_matrix.sh --pct 25 --cells notext,loc,full
#   bash scripts/launch_matrix.sh --pct 15 --preset paper15
#   bash scripts/launch_matrix.sh --jobs "base_pct25|./config/training.yaml,rich_pct25|./config/training_rich.yaml"
#   MEM_PER_JOB_MIB=10000 MAX_PARALLEL=4 bash scripts/launch_matrix.sh --pct 25 --cells notext,loc,full
#
# Presets:
#   paper15  → base + gran_notext/loc/full + rich + stage4 @ 15%
#   wave1    → gran notext/loc/full @ pct (default 25)
#   backlog25→ remaining low-data cells commonly queued
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/_common.sh
source "$SCRIPT_DIR/_common.sh"
lg_med_cd_root
mkdir -p "$LOG_DIR" save_model data/qata_prompt_granularity

PCT=""
CELLS=""
JOBS_CSV=""
PRESET=""
PARALLEL=1
PROTOCOL="launch_matrix"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pct) PCT="$2"; shift 2 ;;
    --cells) CELLS="$2"; shift 2 ;;
    --jobs) JOBS_CSV="$2"; shift 2 ;;
    --preset) PRESET="$2"; shift 2 ;;
    --serial) PARALLEL=0; shift ;;
    --parallel) PARALLEL=1; shift ;;
    --protocol) PROTOCOL="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,14p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 1
      ;;
  esac
done

declare -A GRAN_CFG=(
  [notext]=./config/training_gran_no_text.yaml
  [nature]=./config/training_gran_nature.yaml
  [quantity]=./config/training_gran_quantity.yaml
  [natqty]=./config/training_gran_natqty.yaml
  [natloc]=./config/training_gran_natloc.yaml
  [qtyloc]=./config/training_gran_qtyloc.yaml
  [loc]=./config/training_gran_loc.yaml
  [full]=./config/training_gran_full.yaml
)

declare -a JOB_SPECS=()

add_gran_cells() {
  local pct="$1"
  shift
  local cell cfg abbr
  for cell in "$@"; do
    cfg="${GRAN_CFG[$cell]:-}"
    [[ -n "$cfg" ]] || { echo "Unknown gran cell: $cell" >&2; exit 1; }
    abbr="gran_${cell}_pct${pct}"
    JOB_SPECS+=("${abbr}|${cfg}|${pct}")
  done
}

if [[ -n "$PRESET" ]]; then
  case "$PRESET" in
    paper15)
      PCT=15
      JOB_SPECS=(
        "base_pct15|./config/training.yaml|15"
        "gran_notext_pct15|./config/training_gran_no_text.yaml|15"
        "gran_loc_pct15|./config/training_gran_loc.yaml|15"
        "gran_full_pct15|./config/training_gran_full.yaml|15"
        "rich_pct15|./config/training_rich.yaml|15"
        "stage4_pct15|./config/training_stage4.yaml|15"
      )
      PROTOCOL="pct15_paper_compare"
      ;;
    wave1)
      PCT="${PCT:-25}"
      python3 scripts/generate_granularity_csvs.py >/dev/null
      add_gran_cells "$PCT" notext loc full
      PROTOCOL="retrain_per_granularity_bs32_pct"
      ;;
    backlog25)
      PCT=25
      python3 scripts/generate_granularity_csvs.py >/dev/null
      JOB_SPECS=(
        "rich_pct25|./config/training_rich.yaml|25"
        "stage4_pct25|./config/training_stage4.yaml|25"
        "gran_nature_pct25|./config/training_gran_nature.yaml|25"
        "gran_quantity_pct25|./config/training_gran_quantity.yaml|25"
        "gran_natqty_pct25|./config/training_gran_natqty.yaml|25"
        "gran_natloc_pct25|./config/training_gran_natloc.yaml|25"
      )
      PROTOCOL="lowdata_backlog"
      ;;
    *)
      echo "Unknown preset: $PRESET" >&2
      exit 1
      ;;
  esac
fi

if [[ -n "$JOBS_CSV" ]]; then
  PCT="${PCT:-100}"
  IFS=',' read -ra raw <<< "$JOBS_CSV"
  for spec in "${raw[@]}"; do
    spec="${spec// /}"
    [[ -n "$spec" ]] || continue
    if [[ "$spec" == *"|"*"|"* ]]; then
      JOB_SPECS+=("$spec")
    else
      # abbr|cfg → append pct
      JOB_SPECS+=("${spec}|${PCT}")
    fi
  done
fi

if [[ -n "$CELLS" ]]; then
  PCT="${PCT:-25}"
  python3 scripts/generate_granularity_csvs.py >/dev/null
  IFS=',' read -ra cell_arr <<< "$CELLS"
  add_gran_cells "$PCT" "${cell_arr[@]}"
  PROTOCOL="retrain_per_granularity_bs32_pct"
fi

if [[ ${#JOB_SPECS[@]} -eq 0 ]]; then
  echo "Nothing to run. Pass --preset, --cells, or --jobs." >&2
  exit 1
fi

echo "[launch_matrix] jobs=${#JOB_SPECS[@]} parallel=$PARALLEL pct=${PCT:-mixed} $(date -Iseconds)"

if [[ "$PARALLEL" -eq 0 ]]; then
  fail=0
  for spec in "${JOB_SPECS[@]}"; do
    IFS='|' read -r abbr cfg pct <<<"$spec"
    pct="${pct:-$PCT}"
    lg_med_train_eval "$abbr" "$cfg" "$pct" "$PROTOCOL" || fail=1
  done
  exit "$fail"
fi

declare -a PIDS=() ABBRS=()
for spec in "${JOB_SPECS[@]}"; do
  IFS='|' read -r abbr cfg pct <<<"$spec"
  pct="${pct:-$PCT}"
  if lg_med_has_metrics "$abbr"; then
    echo "[skip] $abbr"
    continue
  fi
  if [[ -f "$LOG_DIR/${abbr}.lock" ]]; then
    echo "[skip] locked $abbr"
    continue
  fi
  lg_med_wait_slot "*_pct${pct}.lock"
  echo "[launch] $abbr free=$(lg_med_gpu_free)MiB"
  (
    lg_med_train_eval "$abbr" "$cfg" "$pct" "$PROTOCOL"
  ) > "$LOG_DIR/${abbr}_launch.nohup" 2>&1 &
  PIDS+=("$!")
  ABBRS+=("$abbr")
  sleep 25
done

echo "[launch_matrix] waiting ${#PIDS[@]}: ${ABBRS[*]:-none}"
fail=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then
    echo "[ok] ${ABBRS[$i]}"
  else
    echo "[fail] ${ABBRS[$i]}"
    fail=1
  fi
done

echo "======== SUMMARY ========"
python3 - <<'PY'
import json
from pathlib import Path
print(f"{'abbr':24s} {'Acc':>8} {'Dice':>8} {'Jac':>8}")
for p in sorted(Path("outputs/runs").glob("*/eval/metrics.json")):
    try:
        d = json.loads(p.read_text())
    except Exception:
        continue
    m = d.get("test_metrics") or {}
    if m.get("test_dice") is None:
        continue
    a = d.get("abbr") or p.parent.parent.name
    print(f"{a:24s} {m['test_acc']:8.4f} {m['test_dice']:8.4f} {m['test_MIoU']:8.4f}")
PY
echo "[launch_matrix] DONE fail=$fail $(date -Iseconds)"
exit "$fail"
