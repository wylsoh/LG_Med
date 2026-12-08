#!/usr/bin/env bash
# Exp3 mix sweep 0/5/15/25%. mix00 reuses Exp2-A1 / Exp1a metrics.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/matrix_logs experiments/exp3_results

# Default serial: Exp3 shares the box with Exp1/2; parallel OOM'd at ~8.5GB×2.
MAX_PARALLEL="${MAX_PARALLEL:-1}"
MEM_PER_JOB_MIB="${MEM_PER_JOB_MIB:-14000}"
LAUNCH_SETTLE_SEC="${LAUNCH_SETTLE_SEC:-90}"

if [[ ! -f data/refer_mix/manifest.jsonl ]]; then
  if [[ -f /root/autodl-tmp/refer_data/refcoco_raw/refcoco/refs\(unc\).p ]]; then
    python scripts/prepare_refer_mix.py --from-refcoco --n 8000 --seed 42
  else
    python scripts/prepare_refer_mix.py --force-synth --n 2000 --seed 42
  fi
else
  echo "[exp3] reuse existing data/refer_mix/manifest.jsonl ($(wc -l < data/refer_mix/manifest.jsonl) lines)"
  # prefer real RefCOCO pack if already built
  if [[ -f /root/autodl-tmp/refer_data/mix_pack_refcoco/manifest.jsonl ]]; then
    ln -sfn /root/autodl-tmp/refer_data/mix_pack_refcoco/manifest.jsonl data/refer_mix/manifest.jsonl
    echo "[exp3] pointed manifest → mix_pack_refcoco"
  fi
fi

free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '
}

# mix00 = protocol-identical to Exp1a / Exp2 A1
if [[ -f experiments/exp2_results/exp2_a1_imagenet.json ]]; then
  python - <<'PY'
import json
from pathlib import Path
src=json.loads(Path('experiments/exp2_results/exp2_a1_imagenet.json').read_text())
m=src.get('test_metrics') or {}
out={
  'exp':'exp3_mix00','refer_mix_ratio':0.0,
  'note':'Identical to Exp1a/Exp2-A1 (no natural mix).',
  'ckpt':src.get('ckpt'),'config':'./config/training_exp3_mix00.yaml',
  'test_metrics':m,
}
Path('experiments/exp3_results/exp3_mix00.json').write_text(json.dumps(out,indent=2))
print('wrote mix00 from A1', m)
PY
fi

train_eval() {
  local tag="$1" cfg="$2"
  local log="outputs/matrix_logs/${tag}.nohup"
  [[ -f experiments/exp3_results/${tag}.json ]] && { echo "[skip] $tag"; return 0; }
  echo "===== TRAIN $tag =====" | tee -a "$log"
  python -u train.py --config "$cfg" --no_log_val_images >>"$log" 2>&1
  local run ckpt
  run=$(ls -1dt outputs/runs/*_"${tag}"* 2>/dev/null | head -1)
  if [[ -f "$run/checkpoints/best.ckpt" ]]; then
    ckpt=$(readlink -f "$run/checkpoints/best.ckpt")
  else
    ckpt=$(readlink -f "$(ls -1t "$run"/checkpoints/epoch*.ckpt | head -1)")
  fi
  echo "===== EVAL $tag (QaTa test only) =====" | tee -a "$log"
  python -u scripts/eval_exp1_families.py \
    --config "$cfg" --ckpt "$ckpt" \
    --families location --neg_eval_n 0 \
    --out_json "/tmp/${tag}_fam.json" >>"$log" 2>&1
  python - <<PY
import json
from pathlib import Path
fam=json.loads(Path('/tmp/${tag}_fam.json').read_text())
loc=(fam.get('by_family') or {}).get('location') or {}
# parse ratio from tag exp3_mix15
tag='${tag}'
pct=int(tag.replace('exp3_mix',''))
out={
  'exp':tag,
  'refer_mix_ratio': pct/100.0,
  'ckpt':'$ckpt',
  'config':'$cfg',
  'test_metrics':{
    'acc':loc.get('acc'),'dice':loc.get('dice'),
    'jaccard':loc.get('jaccard'),'hd95':loc.get('hd95'),'n':loc.get('n'),
  },
  'eval_note':'QaTa medical test only; natural data not used in metrics',
}
Path('experiments/exp3_results/${tag}.json').write_text(json.dumps(out,indent=2))
print('wrote', out)
PY
  ln -sfn "$ckpt" "save_model/${tag}_best.ckpt"
  echo "DONE $tag" | tee -a "$log"
}

echo "[exp3] waiting for exclusive GPU (no Exp1/2 train + VRAM)..."
other_train() {
  pgrep -af 'python -u train.py --config ./config/training_exp[12]' >/dev/null 2>&1
}
while true; do
  free=$(free_mib)
  if other_train; then
    echo "[exp3] free=${free}MiB (blocked: Exp1/2 still training)"
  elif (( free >= MEM_PER_JOB_MIB )); then
    echo "[exp3] free=${free}MiB — launching"
    break
  else
    echo "[exp3] free=${free}MiB (waiting VRAM)"
  fi
  sleep 45
done

declare -a PIDS=()
for item in \
  "exp3_mix05|./config/training_exp3_mix05.yaml" \
  "exp3_mix15|./config/training_exp3_mix15.yaml" \
  "exp3_mix25|./config/training_exp3_mix25.yaml"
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
  # wait until VRAM drops (job reserved) or settle timeout
  for ((i=0; i<LAUNCH_SETTLE_SEC; i+=5)); do
    sleep 5
    free=$(free_mib)
    if (( free + MEM_PER_JOB_MIB < 24000 )); then
      # heuristic: some memory was claimed
      :
    fi
    # if child already died, stop waiting
    if ! kill -0 "$!" 2>/dev/null; then break; fi
  done
done
for pid in "${PIDS[@]+"${PIDS[@]}"}"; do wait "$pid" || true; done
python scripts/summarize_exp3_results.py
echo "ALL Exp3 done"
