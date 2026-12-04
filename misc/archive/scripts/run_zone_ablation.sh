#!/usr/bin/env bash
# Lung-zone location ablation: fields (上中下) vs bands (内中外) vs grid (both).
# Usage:
#   bash scripts/run_zone_ablation.sh              # gen CSVs + train all 3
#   bash scripts/run_zone_ablation.sh --gen-only
#   CELLS="bands grid" bash scripts/run_zone_ablation.sh
set -euo pipefail
cd "$(dirname "$0")/.."

LOG_DIR=outputs/matrix_logs
mkdir -p "$LOG_DIR" data/qata_prompt_enriched save_model

GEN_ONLY=0
if [[ "${1:-}" == "--gen-only" ]]; then
  GEN_ONLY=1
  shift || true
fi

echo "[zone] regenerate enriched prompts (adds bands/grid columns)"
python -u scripts/generate_training_prompts.py --split both --limit 0 \
  2>&1 | tee "$LOG_DIR/zone_generate.log"

for split in train test; do
  src=data/qata_prompt_enriched/${split}.csv
  python scripts/export_prompt_csv_for_training.py \
    --src "$src" --column Description_mask_classic \
    --out data/qata_prompt_enriched/${split}_zone_fields.csv
  python scripts/export_prompt_csv_for_training.py \
    --src "$src" --column Description_mask_bands \
    --out data/qata_prompt_enriched/${split}_zone_bands.csv
  python scripts/export_prompt_csv_for_training.py \
    --src "$src" --column Description_mask_grid \
    --out data/qata_prompt_enriched/${split}_zone_grid.csv
done

if [[ "$GEN_ONLY" == "1" ]]; then
  echo "[zone] gen-only done"
  exit 0
fi

need_free() {
  local need=${1:-9500}
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    free=$((32760 - used))
    echo "[zone $(date +%H:%M:%S)] used=${used}MiB free=${free}MiB need>=${need}"
    if [[ "$free" -ge "$need" ]]; then return 0; fi
    sleep 60
  done
}

CELLS_STR=${CELLS:-"fields bands grid"}
read -r -a CELLS_ARR <<< "$CELLS_STR"

for cell in "${CELLS_ARR[@]}"; do
  abbr="zone_${cell}"
  cfg="./config/training_zone_${cell}.yaml"
  # Skip if another process is already training this abbr (parallel fill).
  if pgrep -af "train\\.py.*--exp_name ${abbr}( |$)" | grep -v grep >/dev/null; then
    echo "[skip] $abbr already training — wait for metrics"
    while true; do
      M=$(ls -1dt outputs/runs/*_"${abbr}"/eval/metrics.json outputs/runs/*_"${abbr}"_*/eval/metrics.json 2>/dev/null | head -1 || true)
      if [[ -n "${M:-}" ]] && python3 - "$M" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
if d.get("placeholder"):
  raise SystemExit(1)
tm=d.get("test_metrics") or {}
sys.exit(0 if tm.get("test_dice") not in (None,) else 1)
PY
      then
        echo "[skip] $abbr metrics ready -> $M"
        break
      fi
      sleep 60
    done
    continue
  fi

  EXIST=$(ls -1dt outputs/runs/*_"${abbr}" outputs/runs/*_"${abbr}"_* 2>/dev/null | head -1 || true)
  if [[ -n "$EXIST" && -f "$EXIST/eval/metrics.json" ]]; then
    if python3 - "$EXIST/eval/metrics.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
if d.get("placeholder"):
  raise SystemExit(1)
tm=d.get("test_metrics") or {}
sys.exit(0 if tm.get("test_dice") is not None else 1)
PY
    then
      echo "[skip] $abbr -> $EXIST"
      continue
    fi
  fi

  need_free 9500
  LOG="$LOG_DIR/${abbr}.log"
  echo "======== TRAIN $abbr ========" | tee "$LOG"
  python -u train.py --config "$cfg" --exp_name "$abbr" --no_log_val_images \
    2>&1 | tee -a "$LOG"
  RUN_DIR=$(grep -oP '\[exp\] run_dir = \K.*' "$LOG" | tail -1 || true)
  if [[ -z "$RUN_DIR" || ! -d "$RUN_DIR" ]]; then
    echo "ERROR: no run_dir for $abbr" >&2
    exit 1
  fi
  BEST="$RUN_DIR/checkpoints/best.ckpt"
  if [[ ! -f "$BEST" ]]; then
    BEST=$(ls -1t "$RUN_DIR"/checkpoints/epoch*.ckpt 2>/dev/null | head -1 || true)
  fi
  if [[ -z "${BEST:-}" || ! -f "$BEST" ]]; then
    echo "ERROR: no ckpt for $abbr" >&2
    exit 1
  fi
  ln -sfn "$(realpath "$BEST")" "save_model/${abbr}_best.ckpt"
  echo "======== EVAL $abbr ========" | tee -a "$LOG"
  mkdir -p "$RUN_DIR/eval"
  python -u evaluate.py --config "$cfg" --ckpt "$BEST" \
    2>&1 | tee "$RUN_DIR/eval/evaluate.log" | tee -a "$LOG"
  python3 - "$RUN_DIR" "$abbr" "$cell" "$BEST" "$cfg" <<'PY'
import json, re, sys
from datetime import datetime
from pathlib import Path
run_dir, abbr, cell, best, cfg = sys.argv[1:6]
text = (Path(run_dir) / "eval" / "evaluate.log").read_text(encoding="utf-8", errors="replace")
m = re.search(
    r"\{[^{}]*'test_loss'[^{}]*'test_acc'[^{}]*'test_dice'[^{}]*'test_MIoU'[^{}]*\}",
    text,
)
metrics = {}
if m:
    d = eval(m.group(0), {"__builtins__": {}})  # noqa: S307
    metrics = {k: float(v) for k, v in d.items()}
else:
    for key in ("test_acc", "test_dice", "test_MIoU", "test_loss"):
        mm = re.search(rf"{key}\s+([0-9.]+)", text)
        if mm:
            metrics[key] = float(mm.group(1))
out = {
    "finished_at": datetime.now().isoformat(timespec="seconds"),
    "abbr": abbr,
    "variant": cell,
    "protocol": "zone_partition_ablation_bs32",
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
done

echo "[zone] ablation finished $(date -Iseconds)"
