#!/usr/bin/env bash
# After Exp1b/1c finish: eval them, launch Exp1d, summarize.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/matrix_logs experiments/exp1_results

eval_tag() {
  local tag="$1" cfg="$2"
  if [[ -f "experiments/exp1_results/${tag}.json" ]]; then
    echo "[eval skip] $tag"
    return 0
  fi
  local run ckpt
  run=$(ls -1dt outputs/runs/*_"${tag}"* 2>/dev/null | head -1 || true)
  [[ -n "$run" ]] || { echo "no run for $tag"; return 1; }
  if [[ -f "$run/checkpoints/best.ckpt" ]]; then
    ckpt=$(readlink -f "$run/checkpoints/best.ckpt")
  else
    ckpt=$(ls -1t "$run"/checkpoints/epoch*.ckpt 2>/dev/null | head -1 || true)
    [[ -n "$ckpt" ]] && ckpt=$(readlink -f "$ckpt")
  fi
  [[ -e "$ckpt" ]] || { echo "no ckpt $tag"; return 1; }
  echo "===== EVAL $tag ====="
  python -u scripts/eval_exp1_families.py \
    --config "$cfg" --ckpt "$ckpt" \
    --families location,disease,opacity,reason --neg_eval_n 200 \
    --out_json "experiments/exp1_results/${tag}.json"
  ln -sfn "$ckpt" "save_model/${tag}_best.ckpt"
  echo "DONE eval $tag"
}

free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }

# Wait until Exp1b train process gone
echo "[watch] waiting for Exp1b train to finish..."
while pgrep -af 'train.py --config ./config/training_exp1b_loc_disease.yaml' | grep -v pgrep >/dev/null; do
  sleep 60
done
echo "[watch] Exp1b train done"
# kill frozen sequential suite if still there
kill -9 13140 2>/dev/null || true

eval_tag exp1b_loc_disease ./config/training_exp1b_loc_disease.yaml

# Launch Exp1d when VRAM allows (and 1c may still be running)
echo "[watch] waiting for VRAM for Exp1d..."
while true; do
  free=$(free_mib)
  n=$(pgrep -af 'train.py --config ./config/training_exp1' | grep -v pgrep | wc -l)
  echo "[watch] free=${free}MiB trains=$n"
  if (( free >= 10000 )); then
    break
  fi
  sleep 60
done

if [[ ! -f experiments/exp1_results/exp1d_fullmix.json ]] \
   && ! pgrep -af 'training_exp1d_fullmix.yaml' | grep -v pgrep >/dev/null; then
  echo "===== TRAIN exp1d_fullmix ====="
  nohup python -u train.py --config ./config/training_exp1d_fullmix.yaml --no_log_val_images \
    > outputs/matrix_logs/exp1d_fullmix.nohup 2>&1 &
  echo "EXP1D_PID=$!"
fi

# Wait for Exp1c
echo "[watch] waiting for Exp1c..."
while pgrep -af 'train.py --config ./config/training_exp1c_loc_opacity.yaml' | grep -v pgrep >/dev/null; do
  sleep 60
done
eval_tag exp1c_loc_opacity ./config/training_exp1c_loc_opacity.yaml

# Wait for Exp1d
echo "[watch] waiting for Exp1d..."
while pgrep -af 'train.py --config ./config/training_exp1d_fullmix.yaml' | grep -v pgrep >/dev/null; do
  sleep 60
done
# if train log exists but no json, eval
if [[ ! -f experiments/exp1_results/exp1d_fullmix.json ]]; then
  sleep 5
  if ls -d outputs/runs/*_exp1d_fullmix* >/dev/null 2>&1; then
    eval_tag exp1d_fullmix ./config/training_exp1d_fullmix.yaml
  fi
fi

python scripts/summarize_exp1_results.py
echo "ALL Exp1 parallel watch done"
