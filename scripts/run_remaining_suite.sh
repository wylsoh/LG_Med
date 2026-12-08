#!/usr/bin/env bash
# High-utilization scheduler: keep 2 train jobs on the 4090 whenever possible
# (~8.5–10GB each → ~18–20GB / 24GB). Serial only for Exp5 contrast (~13GB).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/matrix_logs experiments/{exp1,exp2,exp3,exp4,exp5}_results

LOG=outputs/matrix_logs/remaining_suite.nohup
MAX_PARALLEL="${MAX_PARALLEL:-2}"
MEM_PER_JOB="${MEM_PER_JOB:-10000}"
SETTLE_SEC="${SETTLE_SEC:-50}"

free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '
}

n_trains() {
  # Count GPU compute apps (1 per train job). Do NOT pgrep train.py — that
  # also matches DataLoader workers and falsely blocks the 2nd slot.
  local n
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]' || true)
  echo "${n:-0}"
}

wait_slot() {
  local tag="$1"
  while true; do
    local n free
    n=$(n_trains)
    free=$(free_mib)
    if (( n < MAX_PARALLEL && free >= MEM_PER_JOB )); then
      echo "[$tag] slot ok n_train=$n free=${free}MiB" | tee -a "$LOG"
      return 0
    fi
    echo "[$tag] wait n_train=$n free=${free}MiB (need <$MAX_PARALLEL & ≥${MEM_PER_JOB})" | tee -a "$LOG"
    sleep 25
  done
}

eval_family() {
  local tag="$1" cfg="$2" ckpt="$3" out="$4"
  # eval is light — run when any free ≥6GB
  while (( $(free_mib) < 6000 )); do sleep 20; done
  python -u scripts/eval_exp1_families.py \
    --config "$cfg" --ckpt "$ckpt" \
    --families location --neg_eval_n 0 \
    --out_json "/tmp/${tag}_fam.json" >>"outputs/matrix_logs/${tag}.nohup" 2>&1
  python - <<PY
import json
from pathlib import Path
fam=json.loads(Path('/tmp/${tag}_fam.json').read_text())
loc=(fam.get('by_family') or {}).get('location') or {}
payload=fam if '${tag}'.startswith('exp1') else {
  'exp':'${tag}','ckpt':'$ckpt','config':'$cfg',
  'test_metrics':{'acc':loc.get('acc'),'dice':loc.get('dice'),
    'jaccard':loc.get('jaccard'),'hd95':loc.get('hd95'),'n':loc.get('n')},
}
Path('$out').write_text(json.dumps(payload, indent=2))
print('wrote','$out')
PY
}

train_eval_bg() {
  local tag="$1" cfg="$2" out_json="$3"
  if [[ -f "$out_json" ]]; then
    echo "[skip] $tag (has result)" | tee -a "$LOG"
    return 0
  fi
  # already training this config?
  if pgrep -f "[p]ython -u train.py --config ${cfg}" >/dev/null 2>&1; then
    echo "[skip] $tag (train already running)" | tee -a "$LOG"
    return 0
  fi
  wait_slot "$tag"
  (
    set -e
    echo "===== TRAIN $tag $(date) =====" | tee -a "$LOG" | tee -a "outputs/matrix_logs/${tag}.nohup"
    python -u train.py --config "$cfg" --no_log_val_images >>"outputs/matrix_logs/${tag}.nohup" 2>&1
    run=$(ls -1dt outputs/runs/*_"${tag}"* 2>/dev/null | head -1)
    if [[ -f "$run/checkpoints/best.ckpt" ]]; then
      ckpt=$(readlink -f "$run/checkpoints/best.ckpt")
    else
      ckpt=$(readlink -f "$(ls -1t "$run"/checkpoints/epoch*.ckpt | head -1)")
    fi
    ln -sfn "$ckpt" "save_model/${tag}_best.ckpt"
    echo "===== EVAL $tag =====" | tee -a "$LOG"
    eval_family "$tag" "$cfg" "$ckpt" "$out_json"
    echo "DONE $tag $(date)" | tee -a "$LOG"
  ) &
  echo "[launched] $tag pid=$!" | tee -a "$LOG"
  sleep "$SETTLE_SEC"
}

echo "===== REMAINING SUITE (MAX_PARALLEL=$MAX_PARALLEL) $(date) =====" | tee -a "$LOG"

# RefCOCO manifest
if [[ -f /root/autodl-tmp/refer_data/mix_pack_refcoco/manifest.jsonl ]]; then
  ln -sfn /root/autodl-tmp/refer_data/mix_pack_refcoco/manifest.jsonl data/refer_mix/manifest.jsonl
  echo "[data] RefCOCO $(wc -l < data/refer_mix/manifest.jsonl) lines" | tee -a "$LOG"
fi

# --- Wait for Exp5 contrast job (needs ~13GB alone) ---
if pgrep -f '[p]ython -u train.py --config ./config/training_exp5_textfix' >/dev/null 2>&1; then
  echo "[plan] Exp5 running — keep GPU on it; dual-queue starts after" | tee -a "$LOG"
  while pgrep -f '[p]ython -u train.py --config ./config/training_exp5_textfix' >/dev/null 2>&1; do sleep 40; done
fi

# Exp5 controllability eval if missing
if [[ ! -f experiments/exp5_results/controllability_textfix.json ]]; then
  ckpt=""
  [[ -L save_model/exp5_textfix_best.ckpt || -f save_model/exp5_textfix_best.ckpt ]] && \
    ckpt=$(readlink -f save_model/exp5_textfix_best.ckpt)
  if [[ -z "$ckpt" ]]; then
    run=$(ls -1dt outputs/runs/*_exp5_textfix* 2>/dev/null | head -1 || true)
    [[ -n "${run:-}" ]] && ckpt=$(readlink -f "$(ls -1t "$run"/checkpoints/*.ckpt | head -1)")
  fi
  if [[ -n "${ckpt:-}" ]]; then
    echo "===== Exp5 controllability eval =====" | tee -a "$LOG"
    python -u scripts/eval_exp5_controllability.py \
      --config ./config/training_exp5_textfix.yaml --ckpt "$ckpt" \
      --csv ./data/qata_prompt_exp5/test.csv --subset 400 \
      --out_json ./experiments/exp5_results/controllability_textfix.json \
      --fig_dir ./experiments/figures/exp5_textfix >>"$LOG" 2>&1 || true
    python -u scripts/eval_exp1_families.py \
      --config ./config/training_exp5_textfix.yaml --ckpt "$ckpt" \
      --families location --neg_eval_n 200 \
      --out_json ./experiments/exp5_results/textfix_families.json >>"$LOG" 2>&1 || true
  fi
fi

# --- Exp1c eval (no train) ---
if [[ ! -f experiments/exp1_results/exp1c_loc_opacity.json ]]; then
  ckpt=$(readlink -f save_model/exp1c_loc_opacity_best.ckpt)
  echo "===== EVAL exp1c =====" | tee -a "$LOG"
  python -u scripts/eval_exp1_families.py \
    --config ./config/training_exp1c_loc_opacity.yaml --ckpt "$ckpt" \
    --families location,disease,opacity,reason --neg_eval_n 200 \
    --out_json experiments/exp1_results/exp1c_loc_opacity.json >>"$LOG" 2>&1 || true
fi

# --- Dual-queue train jobs (fill 4090) ---
declare -a JOBS=(
  "exp1d_fullmix|./config/training_exp1d_fullmix.yaml|experiments/exp1_results/exp1d_fullmix.json"
  "exp2_a3_stat_shuffle|./config/training_exp2_a3_stat_shuffle.yaml|experiments/exp2_results/exp2_a3_stat_shuffle.json"
  "exp3_mix05|./config/training_exp3_mix05.yaml|experiments/exp3_results/exp3_mix05.json"
  "exp3_mix15|./config/training_exp3_mix15.yaml|experiments/exp3_results/exp3_mix15.json"
  "exp3_mix25|./config/training_exp3_mix25.yaml|experiments/exp3_results/exp3_mix25.json"
  "exp4_d2|./config/training_exp4_d2.yaml|experiments/exp4_results/exp4_d2.json"
  "exp4_d3_skipfuse|./config/training_exp4_d3_skipfuse.yaml|experiments/exp4_results/exp4_d3_skipfuse.json"
  "exp4_d3_skipfuse_bias|./config/training_exp4_d3_skipfuse_bias.yaml|experiments/exp4_results/exp4_d3_skipfuse_bias.json"
)

# clear failed incomplete result markers for A3 / mixes so they retrain
rm -f experiments/exp2_results/exp2_a3_stat_shuffle.json
rm -f experiments/exp3_results/exp3_mix{05,15,25}.json

for item in "${JOBS[@]}"; do
  IFS='|' read -r tag cfg out <<<"$item"
  train_eval_bg "$tag" "$cfg" "$out"
done

wait || true
python scripts/summarize_exp2_results.py >>"$LOG" 2>&1 || true
python scripts/summarize_exp3_results.py >>"$LOG" 2>&1 || true
python scripts/summarize_exp4_results.py >>"$LOG" 2>&1 || true
python scripts/summarize_exp5_results.py >>"$LOG" 2>&1 || true

echo "===== ALL REMAINING DONE $(date) =====" | tee -a "$LOG"
