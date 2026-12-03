#!/usr/bin/env bash
# Train + evaluate one matrix cell: VARIANT PCT
# Usage: bash scripts/run_pct_cell.sh rich 25
set -euo pipefail
cd "$(dirname "$0")/.."

VARIANT="${1:?variant}"
PCT="${2:?pct}"
SUBSET_SEED="${SUBSET_SEED:-42}"
ABBR="${VARIANT}_pct${PCT}"

config_for() {
  case "$1" in
    base) echo ./config/training.yaml ;;
    rich) echo ./config/training_rich.yaml ;;
    ssl)  echo ./config/training_ssl.yaml ;;
    *) echo "bad variant $1" >&2; exit 1 ;;
  esac
}

CFG=$(config_for "$VARIANT")
LOG_DIR=outputs/matrix_logs
mkdir -p "$LOG_DIR" save_model
LOG="$LOG_DIR/${ABBR}.log"

# Skip if metrics already present
EXIST=$(ls -1dt outputs/runs/*_"${ABBR}" outputs/runs/*_"${ABBR}"_* 2>/dev/null | head -1 || true)
if [[ -n "$EXIST" && -f "$EXIST/eval/metrics.json" ]]; then
  if python - "$EXIST/eval/metrics.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
tm=d.get("test_metrics") or {}
sys.exit(0 if tm.get("test_dice") is not None else 1)
PY
  then
    echo "[skip] $ABBR -> $EXIST"
    exit 0
  fi
fi

echo "======== TRAIN $ABBR ========" | tee "$LOG"
python -u train.py \
  --config "$CFG" \
  --exp_name "$ABBR" \
  --train_data_pct "$PCT" \
  --subset_seed "$SUBSET_SEED" \
  --no_log_val_images \
  2>&1 | tee -a "$LOG"

RUN_DIR=$(grep -oP '\[exp\] run_dir = \K.*' "$LOG" | tail -1 || true)
if [[ -z "$RUN_DIR" || ! -d "$RUN_DIR" ]]; then
  echo "ERROR: no run_dir for $ABBR" >&2
  exit 1
fi
BEST="$RUN_DIR/checkpoints/best.ckpt"
if [[ ! -f "$BEST" ]]; then
  BEST=$(ls -1t "$RUN_DIR"/checkpoints/epoch*.ckpt 2>/dev/null | head -1 || true)
fi
if [[ -z "${BEST:-}" || ! -f "$BEST" ]]; then
  echo "ERROR: no ckpt in $RUN_DIR" >&2
  exit 1
fi

ln -sfn "$(realpath "$BEST")" "save_model/${ABBR}_best.ckpt"

echo "======== EVAL $ABBR ========" | tee -a "$LOG"
mkdir -p "$RUN_DIR/eval"
python -u evaluate.py --config "$CFG" --ckpt "$BEST" 2>&1 | tee "$RUN_DIR/eval/evaluate.log" | tee -a "$LOG"

python - "$RUN_DIR" "$ABBR" "$VARIANT" "$PCT" "$BEST" "$CFG" <<'PY'
import json, re, sys
from datetime import datetime
from pathlib import Path
run_dir, abbr, variant, pct, best, cfg = sys.argv[1:7]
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
    "variant": variant,
    "train_data_pct": int(pct),
    "ckpt": best,
    "config": cfg,
    "n_test": 2113,
    "test_metrics": metrics,
}
path = Path(run_dir) / "eval" / "metrics.json"
path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("Wrote", path, metrics)
PY
echo "[done] $ABBR"
