#!/usr/bin/env bash
# Paper Table-3 style: retrain one model per text granularity (bs=32), then evaluate.
# Usage:
#   bash scripts/run_granularity_retrain.sh              # all 4
#   bash scripts/run_granularity_retrain.sh loc full     # subset
#   WAIT_GPU=1 bash scripts/run_granularity_retrain.sh  # block until GPU free
set -euo pipefail
cd "$(dirname "$0")/.."

LOG_DIR=outputs/matrix_logs
mkdir -p "$LOG_DIR" data/qata_prompt_granularity save_model

python3 scripts/generate_granularity_csvs.py

declare -A CFG=(
  [notext]=./config/training_gran_no_text.yaml
  [nature]=./config/training_gran_nature.yaml
  [quantity]=./config/training_gran_quantity.yaml
  [natqty]=./config/training_gran_natqty.yaml
  [natloc]=./config/training_gran_natloc.yaml
  [qtyloc]=./config/training_gran_qtyloc.yaml
  [loc]=./config/training_gran_loc.yaml
  [full]=./config/training_gran_full.yaml
)

CELLS=("$@")
if [[ ${#CELLS[@]} -eq 0 ]]; then
  CELLS=(notext natqty loc full)
fi

wait_gpu() {
  if [[ "${WAIT_GPU:-0}" != "1" ]]; then
    return 0
  fi
  echo "[wait] waiting for GPU memory < 1000MiB ..."
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [[ "${used:-99999}" -lt 1000 ]]; then
      echo "[wait] GPU free (${used} MiB)"
      return 0
    fi
    sleep 60
  done
}

for cell in "${CELLS[@]}"; do
  cfg="${CFG[$cell]:-}"
  if [[ -z "$cfg" ]]; then
    echo "Unknown cell: $cell (want: notext|nature|quantity|natqty|natloc|qtyloc|loc|full)" >&2
    exit 1
  fi
  abbr="gran_${cell}"
  EXIST=$(ls -1dt outputs/runs/*_"${abbr}" outputs/runs/*_"${abbr}"_* 2>/dev/null | head -1 || true)
  if [[ -n "$EXIST" && -f "$EXIST/eval/metrics.json" ]]; then
    if python3 - "$EXIST/eval/metrics.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
tm=d.get("test_metrics") or {}
sys.exit(0 if tm.get("test_dice") is not None else 1)
PY
    then
      echo "[skip] $abbr -> $EXIST"
      continue
    fi
  fi

  wait_gpu
  LOG="$LOG_DIR/${abbr}.log"
  echo "======== TRAIN $abbr ========" | tee "$LOG"
  python -u train.py \
    --config "$cfg" \
    --exp_name "$abbr" \
    --no_log_val_images \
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
    echo "ERROR: no ckpt in $RUN_DIR" >&2
    exit 1
  fi
  ln -sfn "$(realpath "$BEST")" "save_model/${abbr}_best.ckpt"

  echo "======== EVAL $abbr ========" | tee -a "$LOG"
  mkdir -p "$RUN_DIR/eval"
  python -u evaluate.py --config "$cfg" --ckpt "$BEST" 2>&1 | tee "$RUN_DIR/eval/evaluate.log" | tee -a "$LOG"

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
    "paper_table3": True,
    "protocol": "retrain_per_granularity_bs32",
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

echo "======== SUMMARY ========"
python3 - <<'PY'
import json
from pathlib import Path
rows=[]
for p in sorted(Path("outputs/runs").glob("*_gran_*/eval/metrics.json")):
    d=json.loads(p.read_text())
    m=d.get("test_metrics") or {}
    rows.append((d.get("abbr"), m.get("test_acc"), m.get("test_dice"), m.get("test_MIoU"), str(p)))
print(f"{'abbr':16s} {'Acc':>8} {'Dice':>8} {'Jac':>8}")
for a,acc,dice,jac,_ in rows:
    print(f"{a:16s} {acc:8.4f} {dice:8.4f} {jac:8.4f}" if dice is not None else f"{a:16s} incomplete")
PY
