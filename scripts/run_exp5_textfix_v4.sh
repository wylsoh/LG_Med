#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/matrix_logs experiments/exp5_results experiments/figures/exp5_textfix_v4

LOG=outputs/matrix_logs/exp5_textfix_v4.nohup
: > "$LOG"
echo "===== TRAIN exp5_textfix_v4 =====" | tee -a "$LOG"
python -u train.py --config ./config/training_exp5_textfix_v4.yaml --no_log_val_images >>"$LOG" 2>&1

run=$(ls -1dt outputs/runs/*_exp5_textfix_v4* 2>/dev/null | head -1)
if [[ -f "$run/checkpoints/best.ckpt" ]]; then
  ckpt=$(readlink -f "$run/checkpoints/best.ckpt")
else
  ckpt=$(readlink -f "$(ls -1t "$run"/checkpoints/epoch*.ckpt | head -1)")
fi
ln -sfn "$ckpt" save_model/exp5_textfix_v4_best.ckpt

echo "===== EVAL location Dice =====" | tee -a "$LOG"
python -u scripts/eval_exp1_families.py \
  --config ./config/training_exp5_textfix_v4.yaml --ckpt "$ckpt" \
  --families location --neg_eval_n 200 \
  --out_json ./experiments/exp5_results/textfix_v4_families.json >>"$LOG" 2>&1

echo "===== EVAL controllability =====" | tee -a "$LOG"
python -u scripts/eval_exp5_controllability.py \
  --config ./config/training_exp5_textfix_v4.yaml \
  --ckpt "$ckpt" \
  --csv ./data/qata_prompt_exp5/test.csv \
  --subset 400 \
  --out_json ./experiments/exp5_results/controllability_textfix_v4.json \
  --fig_dir ./experiments/figures/exp5_textfix_v4 >>"$LOG" 2>&1

python3 - <<'PY'
import json
from pathlib import Path
j=json.loads(Path('experiments/exp5_results/controllability_textfix_v4.json').read_text())
print('cross_iou', j.get('cross_prompt_iou_mean'), 'fail', j.get('failure_rate'))
print('neg', j.get('neg_eval'))
print('conclusion', j.get('conclusion'))
f=json.loads(Path('experiments/exp5_results/textfix_v4_families.json').read_text())
print('official_dice', f['overall']['dice'], 'negeval', f.get('neg_eval'))
PY
echo "ALL Exp5 textfix_v4 done" | tee -a "$LOG"
