#!/usr/bin/env bash
# After CXAS caches exist: reconvert fields→bands with CXAS lung geometry, train zone_bands_cxas.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=/root/LG_Med
LOG=outputs/matrix_logs/zone_bands_cxas.log
mkdir -p outputs/matrix_logs

need_test=$(ls outputs/anatomy/qata_test/*_lung.npz 2>/dev/null | wc -l)
need_train=$(ls outputs/anatomy/qata_train/*_lung.npz 2>/dev/null | wc -l)
echo "[pre] test_lung=$need_test train_lung=$need_train $(date -Iseconds)" | tee "$LOG"
if [[ "$need_test" -lt 2000 ]]; then
  echo "Need CXAS test cache first (have $need_test). Abort." | tee -a "$LOG"
  exit 2
fi

echo "======== convert with CXAS geometry ========" | tee -a "$LOG"
python -u scripts/convert_qata_fields_to_bands.py --split both --limit 0 2>&1 | tee -a "$LOG"

# Wait for GPU headroom (don't collide with other trains)
FREE_NEED_MB="${FREE_NEED_MB:-9000}"
free_mb() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '
}
echo "waiting free>=${FREE_NEED_MB}…" | tee -a "$LOG"
while true; do
  f=$(free_mb || echo 0)
  [[ "${f:-0}" -ge "$FREE_NEED_MB" ]] && break
  sleep 90
done

echo "======== TRAIN zone_bands_cxas ========" | tee -a "$LOG"
# reuse bands_from_gt config; distinct exp_name
python -u train.py --config ./config/training_zone_bands_from_gt.yaml \
  --exp_name zone_bands_cxas --no_log_val_images 2>&1 | tee -a "$LOG"
RUN_DIR=$(grep -oP "\[exp\] run_dir = \K.*" "$LOG" | tail -1)
BEST="$RUN_DIR/checkpoints/best.ckpt"
[[ -f "$BEST" ]] || BEST=$(ls -1t "$RUN_DIR"/checkpoints/epoch*.ckpt | head -1)
ln -sfn "$(realpath "$BEST")" save_model/zone_bands_cxas_best.ckpt
mkdir -p "$RUN_DIR/eval"
python -u evaluate.py --config ./config/training_zone_bands_from_gt.yaml --ckpt "$BEST" \
  2>&1 | tee "$RUN_DIR/eval/evaluate.log" | tee -a "$LOG"
echo "[done] zone_bands_cxas $(date -Iseconds)" | tee -a "$LOG"
