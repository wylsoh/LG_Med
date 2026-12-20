#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/matrix_logs experiments/exp5_results experiments/figures/exp5_textfix_v4_gran
LOG=outputs/matrix_logs/exp5_textfix_v4_gran.nohup
: > "$LOG"
echo "===== TRAIN exp5_textfix_v4_gran (短方位句适配) =====" | tee -a "$LOG"
python -u train.py --config ./config/training_exp5_textfix_v4_gran.yaml --no_log_val_images >>"$LOG" 2>&1
run=$(ls -1dt outputs/runs/*_exp5_textfix_v4_gran* 2>/dev/null | head -1)
ckpt=$(readlink -f "$run/checkpoints/best.ckpt")
ln -sfn "$ckpt" save_model/exp5_textfix_v4_gran_best.ckpt
echo "[exp] best=$ckpt" | tee -a "$LOG"
echo "===== EVAL (原版短句表) =====" | tee -a "$LOG"
python -u scripts/eval_exp1_families.py --config ./config/training_exp5_textfix_v4_gran.yaml --ckpt "$ckpt" \
  --families location --neg_eval_n 200 \
  --out_json ./experiments/exp5_results/textfix_v4_gran_families.json >>"$LOG" 2>&1
echo "===== EVAL loc-shuffle =====" | tee -a "$LOG"
python -u scripts/eval_exp5_loc_shuffle.py --config ./config/training_exp5_textfix_v4_gran.yaml --ckpt "$ckpt" \
  --tag textfix_v4_gran --subset 400 \
  --out_json ./experiments/exp5_results/loc_shuffle_textfix_v4_gran.json >>"$LOG" 2>&1
echo "ALL Exp5 textfix_v4_gran done" | tee -a "$LOG"
