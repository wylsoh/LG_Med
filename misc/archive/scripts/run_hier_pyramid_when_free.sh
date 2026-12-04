#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=outputs/matrix_logs/hierpyr_train.log
mkdir -p outputs/matrix_logs
echo "[hierpyr] waiting for GPU mem < 12GB and no conflicting train..." | tee "$LOG"
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  n=$(pgrep -af 'python -u train\.py --config' | grep -E 'exp_name (sized|hierfull|hierpyr)' | grep -v grep | grep -oP -- '--exp_name \K\S+' | sort -u | wc -l)
  # start when at most 1 other heavy job (or free enough for +8GB → used<20000 if one job)
  if [[ "${used:-99999}" -lt 12000 ]]; then
    echo "[hierpyr] GPU free enough (${used} MiB), launching" | tee -a "$LOG"
    break
  fi
  # if only one of sized/hierfull left and mem < 20G, still wait for <12G to be safe with bs32
  sleep 60
done
EXIST=$(ls -1dt outputs/runs/*_hierpyr* outputs/runs/*_hier_pyramid* 2>/dev/null | head -1 || true)
if [[ -n "$EXIST" && -f "$EXIST/eval/metrics.json" ]]; then
  echo "[skip] $EXIST" | tee -a "$LOG"; exit 0
fi
python -u train.py --config ./config/training_hier_pyramid.yaml --exp_name hierpyr --no_log_val_images \
  2>&1 | tee -a "$LOG"
RUN_DIR=$(grep -oP '\[exp\] run_dir = \K.*' "$LOG" | tail -1)
BEST="$RUN_DIR/checkpoints/best.ckpt"
[[ -f "$BEST" ]] || BEST=$(ls -1t "$RUN_DIR"/checkpoints/epoch*.ckpt | head -1)
ln -sfn "$(realpath "$BEST")" save_model/hierpyr_best.ckpt
mkdir -p "$RUN_DIR/eval"
python -u evaluate.py --config ./config/training_hier_pyramid.yaml --ckpt "$BEST" \
  2>&1 | tee "$RUN_DIR/eval/evaluate.log" | tee outputs/matrix_logs/hierpyr_eval.log
python3 - "$RUN_DIR" "$BEST" <<'PY'
import json,re,sys
from datetime import datetime
from pathlib import Path
run_dir,best=sys.argv[1:3]
text=(Path(run_dir)/"eval"/"evaluate.log").read_text(errors="replace")
m=re.search(r"\{[^{}]*'test_loss'[^{}]*'test_acc'[^{}]*'test_dice'[^{}]*'test_MIoU'[^{}]*\}", text)
metrics={}
if m:
  d=eval(m.group(0),{"__builtins__":{}})
  metrics={k:float(v) for k,v in d.items()}
out={"finished_at":datetime.now().isoformat(timespec="seconds"),"abbr":"hierpyr","ckpt":best,"config":"./config/training_hier_pyramid.yaml","n_test":2113,"test_metrics":metrics}
path=Path(run_dir)/"eval"/"metrics.json"
path.write_text(json.dumps(out,indent=2))
print("Wrote",path,metrics)
PY
# auto viz recommended cases
python scripts/viz_coarse_to_fine.py --ckpt "$BEST" --config ./config/training_hier_pyramid.yaml \
  --images \
    mask_sub-S08433_ses-E16090_run-1_bp-chest_vp-ap_dx.png \
    mask_sub-S08077_ses-E18680_run-1_bp-chest_vp-ap_cr.png \
    mask_sub-S08047_ses-E16280_run-1_bp-chest_vp-ap_dx.png \
    mask_sub-S08097_ses-E17492_run-1_bp-chest_vp-ap_dx.png \
  --out outputs/samples/coarse_to_fine \
  2>&1 | tee -a outputs/matrix_logs/hierpyr_viz.log || true
