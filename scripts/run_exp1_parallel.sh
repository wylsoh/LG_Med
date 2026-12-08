#!/usr/bin/env bash
# Parallel Exp1 train (VRAM-aware) + eval when each finishes.
# Usage: bash scripts/run_exp1_parallel.sh
# Env: MAX_PARALLEL=2 (default; 4090 ~8.5GB/job)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/matrix_logs experiments/exp1_results

MAX_PARALLEL="${MAX_PARALLEL:-2}"
MEM_PER_JOB_MIB="${MEM_PER_JOB_MIB:-10000}"

python scripts/generate_exp1_prompt_families.py

JOBS=(
  "exp1a_loc|./config/training_exp1a_loc.yaml"
  "exp1b_loc_disease|./config/training_exp1b_loc_disease.yaml"
  "exp1c_loc_opacity|./config/training_exp1c_loc_opacity.yaml"
  "exp1d_fullmix|./config/training_exp1d_fullmix.yaml"
)

gpu_free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '
}

n_train_procs() {
  pgrep -af 'python -u train.py --config ./config/training_exp1' 2>/dev/null \
    | grep -v pgrep | grep -v '|' | wc -l
}

train_job() {
  local tag="$1" cfg="$2"
  local log="outputs/matrix_logs/${tag}.nohup"
  # skip if result already present
  if [[ -f "experiments/exp1_results/${tag}.json" ]]; then
    echo "[skip] ${tag} already has results"
    return 0
  fi
  # skip if a live train for this config exists
  if pgrep -af "train.py --config ${cfg}" | grep -v pgrep >/dev/null; then
    echo "[skip] ${tag} train already running"
    return 0
  fi
  echo "===== TRAIN ${tag} (parallel) =====" | tee -a "$log"
  python -u train.py --config "$cfg" --no_log_val_images >>"$log" 2>&1
  local rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "TRAIN FAIL ${tag} rc=$rc" | tee -a "$log"
    return $rc
  fi
  local run ckpt
  run=$(ls -1dt outputs/runs/*_"${tag}"* 2>/dev/null | head -1 || true)
  ckpt=""
  if [[ -n "$run" && -f "$run/checkpoints/best.ckpt" ]]; then
    ckpt=$(readlink -f "$run/checkpoints/best.ckpt")
  elif [[ -n "$run" ]]; then
    ckpt=$(ls -1t "$run"/checkpoints/epoch*.ckpt 2>/dev/null | head -1 || true)
    [[ -n "$ckpt" ]] && ckpt=$(readlink -f "$ckpt")
  fi
  if [[ -z "$ckpt" || ! -e "$ckpt" ]]; then
    echo "ERROR: no ckpt for ${tag}" | tee -a "$log"
    return 1
  fi
  echo "===== EVAL ${tag} =====" | tee -a "$log"
  python -u scripts/eval_exp1_families.py \
    --config "$cfg" --ckpt "$ckpt" \
    --families location,disease,opacity,reason \
    --neg_eval_n 200 \
    --out_json "experiments/exp1_results/${tag}.json" >>"$log" 2>&1
  ln -sfn "$ckpt" "save_model/${tag}_best.ckpt"
  echo "DONE ${tag}" | tee -a "$log"
}

# Launch queue with concurrency limit
declare -a PIDS=()
declare -a TAGS=()

for item in "${JOBS[@]}"; do
  tag="${item%%|*}"
  cfg="${item##*|}"
  if [[ -f "experiments/exp1_results/${tag}.json" ]]; then
    echo "[skip done] $tag"
    continue
  fi
  # wait for a free slot (running trains < MAX and free VRAM)
  while true; do
    # reap finished
    still=()
    still_tags=()
    for i in "${!PIDS[@]}"; do
      if kill -0 "${PIDS[$i]}" 2>/dev/null; then
        still+=("${PIDS[$i]}")
        still_tags+=("${TAGS[$i]}")
      else
        wait "${PIDS[$i]}" || true
        echo "[reaped] ${TAGS[$i]}"
      fi
    done
    PIDS=("${still[@]+"${still[@]}"}")
    TAGS=("${still_tags[@]+"${still_tags[@]}"}")
    n=${#PIDS[@]}
    free=$(gpu_free_mib)
    if (( n < MAX_PARALLEL && free >= MEM_PER_JOB_MIB )); then
      break
    fi
    # also allow if no local PIDS but external train holds GPU
    if (( n == 0 && free >= MEM_PER_JOB_MIB )); then
      break
    fi
    sleep 30
  done
  train_job "$tag" "$cfg" &
  pid=$!
  PIDS+=("$pid")
  TAGS+=("$tag")
  echo "[launched] $tag pid=$pid free=$(gpu_free_mib)MiB"
  sleep 45  # let VRAM allocate before next launch check
done

# wait remaining
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" || true
done

python scripts/summarize_exp1_results.py
echo "ALL Exp1 parallel done"
