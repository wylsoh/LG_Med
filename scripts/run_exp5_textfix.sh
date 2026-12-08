#!/usr/bin/env bash
# Exp5 short retrain + re-eval controllability.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/matrix_logs experiments/exp5_results experiments/figures/exp5

MEM_PER_JOB_MIB="${MEM_PER_JOB_MIB:-14000}"
free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '
}
other_train() {
  pgrep -af 'python -u train.py --config ./config/training_exp[1234]' >/dev/null 2>&1
}

echo "[exp5] waiting for exclusive GPU..."
while true; do
  free=$(free_mib)
  if other_train; then
    echo "[exp5] free=${free}MiB (blocked: Exp1-4 training)"
  elif (( free >= MEM_PER_JOB_MIB )); then
    echo "[exp5] free=${free}MiB — launching textfix"
    break
  else
    echo "[exp5] free=${free}MiB (waiting VRAM)"
  fi
  sleep 45
done

LOG=outputs/matrix_logs/exp5_textfix.nohup
echo "===== TRAIN exp5_textfix =====" | tee -a "$LOG"
python -u train.py --config ./config/training_exp5_textfix.yaml --no_log_val_images >>"$LOG" 2>&1

run=$(ls -1dt outputs/runs/*_exp5_textfix* 2>/dev/null | head -1)
if [[ -f "$run/checkpoints/best.ckpt" ]]; then
  ckpt=$(readlink -f "$run/checkpoints/best.ckpt")
else
  ckpt=$(readlink -f "$(ls -1t "$run"/checkpoints/epoch*.ckpt | head -1)")
fi
ln -sfn "$ckpt" save_model/exp5_textfix_best.ckpt

echo "===== EVAL location Dice =====" | tee -a "$LOG"
python -u scripts/eval_exp1_families.py \
  --config ./config/training_exp5_textfix.yaml --ckpt "$ckpt" \
  --families location --neg_eval_n 200 \
  --out_json ./experiments/exp5_results/textfix_families.json >>"$LOG" 2>&1

echo "===== EVAL controllability =====" | tee -a "$LOG"
python -u scripts/eval_exp5_controllability.py \
  --config ./config/training_exp5_textfix.yaml \
  --ckpt "$ckpt" \
  --csv ./data/qata_prompt_exp5/test.csv \
  --subset 400 \
  --out_json ./experiments/exp5_results/controllability_textfix.json \
  --fig_dir ./experiments/figures/exp5_textfix >>"$LOG" 2>&1

python scripts/summarize_exp5_results.py
echo "ALL Exp5 textfix done"
