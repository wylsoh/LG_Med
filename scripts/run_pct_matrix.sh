#!/usr/bin/env bash
# Train + official evaluate: {base, rich, ssl} × {25, 50, 100}% train data.
# Resume-safe: skips a cell if outputs/runs/*_<abbr>/eval/metrics.json already has test_dice.
set -euo pipefail
cd "$(dirname "$0")/.."
source /root/miniconda3/etc/profile.d/conda.sh 2>/dev/null || true

VARIANTS=("base" "rich" "ssl")
PCTS=(25 50 100)
SUBSET_SEED="${SUBSET_SEED:-42}"
ONLY_VARIANT="${ONLY_VARIANT:-}"
ONLY_PCT="${ONLY_PCT:-}"

config_for() {
  case "$1" in
    base) echo ./config/training.yaml ;;
    rich) echo ./config/training_rich.yaml ;;
    ssl)  echo ./config/training_ssl.yaml ;;
    *) echo "bad variant $1" >&2; exit 1 ;;
  esac
}

abbr_for() {
  # experiment_name passed to train → folder stem abbreviate
  echo "${1}_pct${2}"
}

already_done() {
  local abbr="$1"
  local f
  # newest matching run with metrics
  f=$(ls -1dt outputs/runs/*_"${abbr}" outputs/runs/*_"${abbr}"_* 2>/dev/null | head -1 || true)
  if [[ -n "$f" && -f "$f/eval/metrics.json" ]]; then
    python - "$f/eval/metrics.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
tm=d.get("test_metrics") or d.get("test") or {}
ok=tm.get("test_dice") is not None or tm.get("dice") is not None
sys.exit(0 if ok else 1)
PY
    return $?
  fi
  return 1
}

run_cell() {
  local variant="$1" pct="$2"
  local cfg abbr exp log run_dir best
  cfg=$(config_for "$variant")
  abbr=$(abbr_for "$variant" "$pct")
  exp="$abbr"

  if already_done "$abbr"; then
    echo "[skip] $abbr already has eval/metrics.json"
    return 0
  fi

  echo "======== TRAIN $variant pct=$pct ========"
  log=$(mktemp /tmp/train_"${abbr}"_XXXX.log)
  python -u train.py \
    --config "$cfg" \
    --exp_name "$exp" \
    --train_data_pct "$pct" \
    --subset_seed "$SUBSET_SEED" \
    --no_log_val_images \
    2>&1 | tee "$log"

  run_dir=$(grep -oP '\[exp\] run_dir = \K.*' "$log" | tail -1 || true)
  if [[ -z "$run_dir" || ! -d "$run_dir" ]]; then
    echo "ERROR: could not resolve run_dir for $abbr" >&2
    exit 1
  fi
  best="$run_dir/checkpoints/best.ckpt"
  if [[ ! -f "$best" ]]; then
    best=$(ls -1t "$run_dir"/checkpoints/epoch*.ckpt 2>/dev/null | head -1 || true)
  fi
  if [[ -z "$best" || ! -f "$best" ]]; then
    echo "ERROR: no checkpoint in $run_dir/checkpoints" >&2
    exit 1
  fi

  mkdir -p save_model
  ln -sfn "$(realpath "$best")" "save_model/${abbr}_best.ckpt"
  echo "[eval] ckpt=$best"

  echo "======== EVAL $variant pct=$pct ========"
  mkdir -p "$run_dir/eval"
  python -u evaluate.py --config "$cfg" --ckpt "$best" 2>&1 | tee "$run_dir/eval/evaluate.log"
  python - "$run_dir" "$abbr" "$variant" "$pct" "$best" "$cfg" <<'PY'
import json, re, sys
from datetime import datetime
from pathlib import Path
run_dir, abbr, variant, pct, best, cfg = sys.argv[1:7]
log = Path(run_dir) / "eval" / "evaluate.log"
text = log.read_text(encoding="utf-8", errors="replace")
m = re.search(
    r"\{[^{}]*'test_loss'[^{}]*'test_acc'[^{}]*'test_dice'[^{}]*'test_MIoU'[^{}]*\}",
    text,
)
metrics = {}
if m:
    # safe-ish parse of single-quoted dict
    d = eval(m.group(0), {"__builtins__": {}})  # noqa: S307 — local log only
    metrics = {k: float(v) for k, v in d.items()}
else:
    # table fallback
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
}

for v in "${VARIANTS[@]}"; do
  if [[ -n "$ONLY_VARIANT" && "$v" != "$ONLY_VARIANT" ]]; then
    continue
  fi
  for p in "${PCTS[@]}"; do
    if [[ -n "$ONLY_PCT" && "$p" != "$ONLY_PCT" ]]; then
      continue
    fi
    if [[ "$v" == "ssl" ]]; then
      if [[ ! -f ./data/qata_prompt_enriched/train_ssl.csv ]]; then
        echo "ERROR: missing train_ssl.csv — run scripts/generate_ssl_prompts.py first" >&2
        exit 1
      fi
    fi
    if [[ "$v" == "rich" ]]; then
      if [[ ! -f ./data/qata_prompt_enriched/train_rich.csv ]]; then
        echo "ERROR: missing train_rich.csv" >&2
        exit 1
      fi
    fi
    run_cell "$v" "$p"
  done
done

# restore default medseg
if [[ -f save_model/base_best.ckpt ]]; then
  ln -sfn base_best.ckpt save_model/medseg.ckpt
fi
echo "Matrix done. Default medseg restored to base_best if present."
