#!/usr/bin/env bash
# Install CXAS into conda env `cxas` (Python>=3.10 required by upstream).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CXAS_SRC="${CXAS_SRC:-/root/autodl-tmp/ChestXRayAnatomySegmentation}"
ENV_NAME="${ENV_NAME:-cxas}"

source /root/miniconda3/etc/profile.d/conda.sh
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export CXAS_NO_WELCOME=1
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -y -n "$ENV_NAME" python=3.10 pip
fi
conda activate "$ENV_NAME"

python -V
if ! python -c "import torch" 2>/dev/null; then
  echo "[setup] installing torch (cu118)…"
  pip install -U pip
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
fi

if [[ ! -d "$CXAS_SRC/.git" ]]; then
  git clone --depth 1 https://github.com/ConstantinSeibold/ChestXRayAnatomySegmentation.git "$CXAS_SRC"
fi
pip install -e "$CXAS_SRC"
python - <<'PY'
from cxas import CXAS
print("[ok] CXAS importable")
PY
echo "[done] activate with: conda activate $ENV_NAME"
echo "       smoke: python $ROOT/scripts/export_cxas_qata.py --split test --limit 4 --device cpu"
