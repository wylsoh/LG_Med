#!/usr/bin/env bash
# Exp2 vision-init ablation. Waits for free VRAM, runs A0+A3 (MAX_PARALLEL=2).
# A1 reuses Exp1a (protocol-identical). A2 skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/matrix_logs experiments/exp2_results

MAX_PARALLEL="${MAX_PARALLEL:-2}"
MEM_PER_JOB_MIB="${MEM_PER_JOB_MIB:-10000}"

free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '
}

# --- A1: alias Exp1a (ImageNet + location text) ---
if [[ -f experiments/exp1_results/exp1a_loc.json ]]; then
  python - <<'PY'
import json, shutil
from pathlib import Path
src = Path("experiments/exp1_results/exp1a_loc.json")
dst = Path("experiments/exp2_results/exp2_a1_imagenet.json")
data = json.loads(src.read_text())
loc = (data.get("by_family") or {}).get("location") or data.get("overall", {}).get("primary") or {}
out = {
  "exp": "exp2_a1_imagenet",
  "vision_init": "imagenet",
  "note": "Protocol-identical to Exp1a (location text + ImageNet ConvNeXt); metrics reused.",
  "ckpt": data.get("ckpt"),
  "config": "./config/training_exp2_a1_imagenet.yaml",
  "test_metrics": {
    "acc": loc.get("acc"),
    "dice": loc.get("dice"),
    "jaccard": loc.get("jaccard"),
    "hd95": loc.get("hd95"),
    "n": loc.get("n"),
  },
  "source_exp1a": str(src),
}
dst.write_text(json.dumps(out, indent=2))
print(f"Wrote {dst}")
ckpt = data.get("ckpt")
if ckpt:
    from pathlib import Path as P
    link = P("save_model/exp2_a1_imagenet_best.ckpt")
    if P(ckpt).exists():
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(ckpt)
        print(f"Linked {link} -> {ckpt}")
PY
else
  echo "WARN: Exp1a results missing; A1 will need a full train later"
fi

# A2 skip note
cat > experiments/exp2_results/exp2_a2_medical_SKIPPED.json <<'EOF'
{
  "exp": "exp2_a2_medical",
  "vision_init": "medical",
  "status": "skipped",
  "reason": "No ConvNeXt-Tiny medical-domain checkpoint compatible with LanGuide AutoModel encoder. RadImageNet provides ResNet/DenseNet/Inception only; public CXR ConvNeXt checkpoints are Base/Large and non-drop-in without architecture changes (forbidden in Exp2)."
}
EOF

train_eval() {
  local tag="$1" cfg="$2"
  local log="outputs/matrix_logs/${tag}.nohup"
  if [[ -f "experiments/exp2_results/${tag}.json" ]]; then
    echo "[skip] $tag"
    return 0
  fi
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
fam = json.loads(Path("/tmp/${tag}_fam.json").read_text())
loc = (fam.get("by_family") or {}).get("location") or {}
out = {
  "exp": "${tag}",
  "vision_init": "${tag}".split("_", 2)[-1] if False else None,
  "ckpt": "$ckpt",
  "config": "$cfg",
  "test_metrics": {
    "acc": loc.get("acc"),
    "dice": loc.get("dice"),
    "jaccard": loc.get("jaccard"),
    "hd95": loc.get("hd95"),
    "n": loc.get("n"),
  },
}
# fix vision_init label
tag = "${tag}"
out["vision_init"] = {
  "exp2_a0_random": "random",
  "exp2_a3_stat_shuffle": "imagenet_stat_shuffle",
}.get(tag, tag)
Path("experiments/exp2_results/${tag}.json").write_text(json.dumps(out, indent=2))
print("wrote", "experiments/exp2_results/${tag}.json", out["test_metrics"])
PY
  ln -sfn "$ckpt" "save_model/${tag}_best.ckpt"
  echo "DONE $tag" | tee -a "$log"
}

# Wait until we can fit jobs (Exp1 may still be running)
echo "[exp2] waiting for VRAM (need ~${MEM_PER_JOB_MIB}MiB, prefer dual slot)..."
while true; do
  free=$(free_mib)
  n=$(pgrep -af 'python -u train.py' | grep -v pgrep | grep -c 'train.py' || true)
  echo "[exp2] free=${free}MiB train_procs≈$n"
  # start when at least one slot free
  if (( free >= MEM_PER_JOB_MIB )); then
    break
  fi
  sleep 45
done

declare -a PIDS=()
for item in "exp2_a0_random|./config/training_exp2_a0_random.yaml" "exp2_a3_stat_shuffle|./config/training_exp2_a3_stat_shuffle.yaml"; do
  tag="${item%%|*}"
  cfg="${item##*|}"
  # wait for slot
  while true; do
    still=()
    for pid in "${PIDS[@]+"${PIDS[@]}"}"; do
      if kill -0 "$pid" 2>/dev/null; then still+=("$pid"); else wait "$pid" || true; fi
    done
    PIDS=("${still[@]+"${still[@]}"}")
    free=$(free_mib)
    if (( ${#PIDS[@]} < MAX_PARALLEL && free >= MEM_PER_JOB_MIB )); then
      break
    fi
    sleep 30
  done
  train_eval "$tag" "$cfg" &
  PIDS+=("$!")
  echo "[launched] $tag pid=$! free=$(free_mib)"
  sleep 40
done

for pid in "${PIDS[@]+"${PIDS[@]}"}"; do
  wait "$pid" || true
done

python scripts/summarize_exp2_results.py
echo "ALL Exp2 done"
