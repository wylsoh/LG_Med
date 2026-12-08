#!/usr/bin/env bash
# One-shot reproduce recommended stack (Exp1–Exp5).
# Recommended: Exp1a location + ImageNet + 3×GuideDecoder (+ optional Exp5 textfix).
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== 0. Prompt CSVs ==="
python scripts/generate_exp1_prompt_families.py
python scripts/build_exp5_prompt_csv.py

echo "=== 1. Train recommended (Exp1a) ==="
python -u train.py --config ./config/training_exp1a_loc.yaml --no_log_val_images

CKPT=$(readlink -f save_model/exp1a_loc_best.ckpt)

echo "=== 2. Eval families ==="
python -u scripts/eval_exp1_families.py \
  --config ./config/training_exp1a_loc.yaml --ckpt "$CKPT" \
  --families location,disease,opacity,reason --neg_eval_n 200 \
  --out_json ./experiments/exp1_results/exp1a_loc.json

echo "=== 3. Exp5 controllability ==="
python -u scripts/eval_exp5_controllability.py \
  --config ./config/training_exp1a_loc.yaml --ckpt "$CKPT" \
  --csv ./data/qata_prompt_exp5/test.csv --subset 400 \
  --out_json ./experiments/exp5_results/controllability.json \
  --fig_dir ./experiments/figures/exp5

echo "=== 4. Optional textfix (neg+contrast) ==="
if [[ "${RUN_TEXTFIX:-1}" == "1" ]]; then
  python -u train.py --config ./config/training_exp5_textfix.yaml --no_log_val_images
  FIX=$(readlink -f save_model/exp5_textfix_best.ckpt)
  python -u scripts/eval_exp5_controllability.py \
    --config ./config/training_exp5_textfix.yaml --ckpt "$FIX" \
    --csv ./data/qata_prompt_exp5/test.csv --subset 400 \
    --out_json ./experiments/exp5_results/controllability_textfix.json \
    --fig_dir ./experiments/figures/exp5_textfix
fi

python scripts/summarize_exp5_results.py
echo "Done. See experiments/FINAL_RECOMMENDATION.md"
