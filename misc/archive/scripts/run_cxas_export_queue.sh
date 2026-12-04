#!/usr/bin/env bash
# Wait for free GPU VRAM, then export CXAS lung/zones for QaTa.
# Order: smoke → full test → conceptual viz → full train (for later zone_bands_cxas).
set -euo pipefail
cd "$(dirname "$0")/.."
source /root/miniconda3/etc/profile.d/conda.sh
conda activate cxas
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export CXAS_NO_WELCOME=1

LOG=outputs/matrix_logs/cxas_export.log
mkdir -p outputs/matrix_logs outputs/anatomy
FREE_NEED_MB="${FREE_NEED_MB:-6000}"
DO_TRAIN="${DO_TRAIN:-1}"

free_mb() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '
}

echo "======== CXAS export queue $(date -Iseconds) ========" | tee -a "$LOG"

# If an export is already running, just wait for it then continue train/viz
if pgrep -f 'export_cxas_qata.py --split test' >/dev/null 2>&1; then
  echo "test export already running — waiting…" | tee -a "$LOG"
  while pgrep -f 'export_cxas_qata.py --split test' >/dev/null 2>&1; do
    n=$(ls outputs/anatomy/qata_test/*_lung.npz 2>/dev/null | wc -l)
    echo "$(date -Iseconds) test_lung_npz=$n/2113 free=$(free_mb)MiB" | tee -a "$LOG"
    sleep 60
  done
else
  echo "waiting for free VRAM >= ${FREE_NEED_MB} MiB…" | tee -a "$LOG"
  while true; do
    f=$(free_mb || echo 0)
    echo "$(date -Iseconds) free=${f} MiB" | tee -a "$LOG"
    if [[ "${f:-0}" -ge "$FREE_NEED_MB" ]]; then
      break
    fi
    sleep 90
  done
  echo "======== full QaTa test ========" | tee -a "$LOG"
  python -u scripts/export_cxas_qata.py --split test --limit 0 --device 0 --skip-existing \
    2>&1 | tee -a "$LOG"
fi

echo "======== conceptual viz w/ CXAS ========" | tee -a "$LOG"
python -u scripts/viz_conceptual_zones.py --split test --names \
  mask_sub-S08074_ses-E18689_run-1_bp-chest_vp-ap_cr.png \
  mask_sub-S08047_ses-E16628_run-1_bp-chest_vp-ap_dx.png \
  mask_sub-S08077_ses-E18680_run-1_bp-chest_vp-ap_cr.png \
  mask_sub-S08097_ses-E17492_run-1_bp-chest_vp-ap_dx.png \
  2>&1 | tee -a "$LOG" || true

if [[ "$DO_TRAIN" == "1" ]]; then
  echo "======== full QaTa train (DO_TRAIN=1) ========" | tee -a "$LOG"
  while true; do
    f=$(free_mb || echo 0)
    if [[ "${f:-0}" -ge "$FREE_NEED_MB" ]]; then
      break
    fi
    echo "$(date -Iseconds) wait train-export free=${f} MiB" | tee -a "$LOG"
    sleep 90
  done
  python -u scripts/export_cxas_qata.py --split train --limit 0 --device 0 --skip-existing \
    2>&1 | tee -a "$LOG"
fi

echo "[done] CXAS export $(date -Iseconds)" | tee -a "$LOG"
echo "Next (optional): bash scripts/run_zone_bands_cxas.sh  # reconvert+train with CXAS geometry"
