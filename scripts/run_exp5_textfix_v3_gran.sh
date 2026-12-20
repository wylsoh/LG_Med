#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/matrix_logs experiments/exp5_results experiments/figures/exp5_textfix_v3_gran
LOG=outputs/matrix_logs/exp5_textfix_v3_gran.nohup
: > "$LOG"
echo "===== TRAIN exp5_textfix_v3_gran =====" | tee -a "$LOG"
python -u train.py --config ./config/training_exp5_textfix_v3_gran.yaml --no_log_val_images >>"$LOG" 2>&1
run=$(ls -1dt outputs/runs/*_exp5_textfix_v3_gran* 2>/dev/null | head -1)
ckpt=$(readlink -f "$run/checkpoints/best.ckpt")
ln -sfn "$ckpt" save_model/exp5_textfix_v3_gran_best.ckpt
echo "[exp] best=$ckpt" | tee -a "$LOG"
python -u scripts/eval_exp1_families.py --config ./config/training_exp5_textfix_v3_gran.yaml --ckpt "$ckpt" \
  --families location --neg_eval_n 200 --out_json ./experiments/exp5_results/textfix_v3_gran_families.json >>"$LOG" 2>&1
python -u scripts/eval_exp5_controllability.py --config ./config/training_exp5_textfix_v3_gran.yaml --ckpt "$ckpt" \
  --csv /root/LG_Med/data/QaTa-COV19-v2/prompt_gran/test_location.csv --subset 400 \
  --out_json ./experiments/exp5_results/controllability_textfix_v3_gran.json \
  --fig_dir ./experiments/figures/exp5_textfix_v3_gran >>"$LOG" 2>&1
python -u scripts/eval_exp5_loc_shuffle.py --config ./config/training_exp5_textfix_v3_gran.yaml --ckpt "$ckpt" \
  --tag textfix_v3_gran --subset 400 --out_json ./experiments/exp5_results/loc_shuffle_textfix_v3_gran.json >>"$LOG" 2>&1
echo "ALL Exp5 textfix_v3_gran done" | tee -a "$LOG"
