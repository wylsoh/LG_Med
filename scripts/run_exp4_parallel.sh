#!/usr/bin/env bash
# Exp4: GuideDecoder depth 1/2/3 + deep skip-fuse (+ optional disease bias).
# Fixed stack: Exp1a location + Exp2-A1 ImageNet + mix00 (no natural mix until Exp3 picks better).
# D3 baseline reuses Exp1a / Exp2-A1 metrics.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/matrix_logs experiments/exp4_results

MAX_PARALLEL="${MAX_PARALLEL:-1}"
MEM_PER_JOB_MIB="${MEM_PER_JOB_MIB:-14000}"
LAUNCH_SETTLE_SEC="${LAUNCH_SETTLE_SEC:-60}"

free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '
}

# D3 protocol-identical to Exp1a / Exp2-A1
if [[ -f experiments/exp2_results/exp2_a1_imagenet.json ]]; then
  python - <<'PY'
import json
from pathlib import Path
src=json.loads(Path('experiments/exp2_results/exp2_a1_imagenet.json').read_text())
m=src.get('test_metrics') or {}
out={
  'exp':'exp4_d3','n_guide_decoders':3,'skip_fuse':'none','disease_bias':False,
  'note':'Identical to Exp1a/Exp2-A1 (3×GuideDecoder paper default).',
  'ckpt':src.get('ckpt'),'config':'./config/training_exp4_d3.yaml',
  'test_metrics':m,
  'params': None,
}
Path('experiments/exp4_results/exp4_d3.json').write_text(json.dumps(out,indent=2))
print('wrote exp4_d3 from A1', m)
PY
fi

# param counts for all variants (CPU, no train)
python scripts/count_exp4_params.py || true

train_eval() {
  local tag="$1" cfg="$2"
  local log="outputs/matrix_logs/${tag}.nohup"
  [[ -f experiments/exp4_results/${tag}.json ]] && { echo "[skip] $tag"; return 0; }
  echo "===== TRAIN $tag =====" | tee -a "$log"
  python -u train.py --config "$cfg" --no_log_val_images >>"$log" 2>&1
  local run ckpt
  run=$(ls -1dt outputs/runs/*_"${tag}"* 2>/dev/null | head -1)
  if [[ -f "$run/checkpoints/best.ckpt" ]]; then
    ckpt=$(readlink -f "$run/checkpoints/best.ckpt")
  else
    ckpt=$(readlink -f "$(ls -1t "$run"/checkpoints/epoch*.ckpt | head -1)")
  fi
  echo "===== EVAL $tag =====" | tee -a "$log"
  python -u scripts/eval_exp1_families.py \
    --config "$cfg" --ckpt "$ckpt" \
    --families location --neg_eval_n 0 \
    --out_json "/tmp/${tag}_fam.json" >>"$log" 2>&1
  python - <<PY
import json
from pathlib import Path
fam=json.loads(Path('/tmp/${tag}_fam.json').read_text())
loc=(fam.get('by_family') or {}).get('location') or {}
tag='${tag}'
params=None
pp=Path('experiments/exp4_results/params.json')
if pp.exists():
  params=(json.loads(pp.read_text()).get(tag) or {}).get('total')
out={
  'exp':tag,
  'ckpt':'$ckpt',
  'config':'$cfg',
  'test_metrics':{
    'acc':loc.get('acc'),'dice':loc.get('dice'),
    'jaccard':loc.get('jaccard'),'hd95':loc.get('hd95'),'n':loc.get('n'),
  },
  'params': params,
}
Path('experiments/exp4_results/${tag}.json').write_text(json.dumps(out,indent=2))
print('wrote', out)
PY
  ln -sfn "$ckpt" "save_model/${tag}_best.ckpt"
  echo "DONE $tag" | tee -a "$log"
}

echo "[exp4] waiting for exclusive GPU (Exp1/2/3 idle + VRAM)..."
other_train() {
  pgrep -af 'python -u train.py --config ./config/training_exp[123]' >/dev/null 2>&1
}
while true; do
  free=$(free_mib)
  if other_train; then
    echo "[exp4] free=${free}MiB (blocked: Exp1/2/3 still training)"
  elif (( free >= MEM_PER_JOB_MIB )); then
    echo "[exp4] free=${free}MiB — launching"
    break
  else
    echo "[exp4] free=${free}MiB (waiting VRAM)"
  fi
  sleep 45
done

declare -a PIDS=()
for item in \
  "exp4_d1|./config/training_exp4_d1.yaml" \
  "exp4_d2|./config/training_exp4_d2.yaml" \
  "exp4_d3_skipfuse|./config/training_exp4_d3_skipfuse.yaml" \
  "exp4_d3_skipfuse_bias|./config/training_exp4_d3_skipfuse_bias.yaml"
 do
  tag="${item%%|*}"; cfg="${item##*|}"
  while true; do
    still=()
    for pid in "${PIDS[@]+"${PIDS[@]}"}"; do
      if kill -0 "$pid" 2>/dev/null; then still+=("$pid"); else wait "$pid" || true; fi
    done
    PIDS=("${still[@]+"${still[@]}"}")
    free=$(free_mib)
    if (( ${#PIDS[@]} < MAX_PARALLEL && free >= MEM_PER_JOB_MIB )); then break; fi
    sleep 30
  done
  train_eval "$tag" "$cfg" &
  PIDS+=("$!")
  echo "[launched] $tag pid=$!"
  sleep "$LAUNCH_SETTLE_SEC"
done
for pid in "${PIDS[@]+"${PIDS[@]}"}"; do wait "$pid" || true; done
python scripts/summarize_exp4_results.py
echo "ALL Exp4 done"
