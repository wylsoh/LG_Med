#!/usr/bin/env bash
# After generate_training_prompts finishes: export → eval smoke+full → train+eval sized.
set -euo pipefail
cd "$(dirname "$0")/.."
LOG_DIR=outputs/matrix_logs
mkdir -p "$LOG_DIR" save_model data/qata_prompt_enriched
LOG="$LOG_DIR/sized_pipeline.log"

# Wait for generator if still running
GEN_PID_FILE="$LOG_DIR/generate_sized_prompts.pid"
if [[ -f "$GEN_PID_FILE" ]]; then
  gpid=$(cat "$GEN_PID_FILE")
  if kill -0 "$gpid" 2>/dev/null; then
    echo "[wait] generate_training_prompts pid=$gpid" | tee -a "$LOG"
    while kill -0 "$gpid" 2>/dev/null; do sleep 20; done
    echo "[wait] generator done" | tee -a "$LOG"
  fi
fi

# Ensure enriched CSVs have sized column; regenerate if missing
need_gen=0
for f in data/qata_prompt_enriched/train.csv data/qata_prompt_enriched/test.csv; do
  if [[ ! -f "$f" ]] || ! python3 -c "import pandas as pd; df=pd.read_csv('$f'); assert 'Description_mask_sized' in df.columns"; then
    need_gen=1
  fi
done
if [[ "$need_gen" == "1" ]]; then
  echo "[gen] regenerating enriched CSVs" | tee -a "$LOG"
  python3 -u scripts/generate_training_prompts.py --split both --limit 0 2>&1 | tee -a "$LOG"
fi

echo "[export] sized CSVs" | tee -a "$LOG"
python3 scripts/export_prompt_csv_for_training.py \
  --src data/qata_prompt_enriched/train.csv \
  --column Description_mask_sized \
  --out data/qata_prompt_enriched/train_sized.csv 2>&1 | tee -a "$LOG"
python3 scripts/export_prompt_csv_for_training.py \
  --src data/qata_prompt_enriched/test.csv \
  --column Description_mask_sized \
  --out data/qata_prompt_enriched/test_sized.csv 2>&1 | tee -a "$LOG"

CKPT=./save_model/base_best.ckpt
[[ -f "$CKPT" ]] || CKPT=./save_model/medseg.ckpt

echo "[eval] smoke n=128 ckpt=$CKPT" | tee -a "$LOG"
python -u agent_prompt/eval_prompt_variants.py \
  --ckpt "$CKPT" \
  --enriched-csv ./data/qata_prompt_enriched/test.csv \
  --limit 128 \
  --out agent_prompt/runs/eval_prompt_variants_sized_smoke.json \
  2>&1 | tee -a "$LOG" | tee "$LOG_DIR/eval_sized_smoke.log"

echo "[eval] full n=2113" | tee -a "$LOG"
python -u agent_prompt/eval_prompt_variants.py \
  --ckpt "$CKPT" \
  --enriched-csv ./data/qata_prompt_enriched/test.csv \
  --limit 0 \
  --out agent_prompt/runs/eval_prompt_variants_sized_test.json \
  2>&1 | tee -a "$LOG" | tee "$LOG_DIR/eval_sized_full.log"

EXIST=$(ls -1dt outputs/runs/*_sized outputs/runs/*_sized_* 2>/dev/null | head -1 || true)
if [[ -n "$EXIST" && -f "$EXIST/eval/metrics.json" ]]; then
  if python3 - "$EXIST/eval/metrics.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
sys.exit(0 if (d.get("test_metrics") or {}).get("test_dice") is not None else 1)
PY
  then
    echo "[skip] sized already done -> $EXIST" | tee -a "$LOG"
    exit 0
  fi
fi

echo "[train] sized bs32" | tee -a "$LOG"
python -u train.py \
  --config ./config/training_sized.yaml \
  --exp_name sized \
  --no_log_val_images \
  2>&1 | tee -a "$LOG" | tee "$LOG_DIR/sized_train.log"

RUN_DIR=$(grep -oP '\[exp\] run_dir = \K.*' "$LOG_DIR/sized_train.log" | tail -1 || true)
BEST="$RUN_DIR/checkpoints/best.ckpt"
if [[ ! -f "$BEST" ]]; then
  BEST=$(ls -1t "$RUN_DIR"/checkpoints/epoch*.ckpt 2>/dev/null | head -1 || true)
fi
ln -sfn "$(realpath "$BEST")" save_model/sized_best.ckpt
mkdir -p "$RUN_DIR/eval"
echo "[eval] sized ckpt=$BEST" | tee -a "$LOG"
python -u evaluate.py --config ./config/training_sized.yaml --ckpt "$BEST" \
  2>&1 | tee "$RUN_DIR/eval/evaluate.log" | tee -a "$LOG" | tee "$LOG_DIR/sized_eval.log"

python3 - "$RUN_DIR" "$BEST" <<'PY'
import json, re, sys
from datetime import datetime
from pathlib import Path
run_dir, best = sys.argv[1:3]
text = (Path(run_dir) / "eval" / "evaluate.log").read_text(encoding="utf-8", errors="replace")
m = re.search(r"\{[^{}]*'test_loss'[^{}]*'test_acc'[^{}]*'test_dice'[^{}]*'test_MIoU'[^{}]*\}", text)
metrics = {}
if m:
    d = eval(m.group(0), {"__builtins__": {}})
    metrics = {k: float(v) for k, v in d.items()}
out = {
    "finished_at": datetime.now().isoformat(timespec="seconds"),
    "abbr": "sized",
    "ckpt": best,
    "config": "./config/training_sized.yaml",
    "n_test": 2113,
    "test_metrics": metrics,
}
path = Path(run_dir) / "eval" / "metrics.json"
path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("Wrote", path, metrics)
PY

echo "[done] sized pipeline" | tee -a "$LOG"
