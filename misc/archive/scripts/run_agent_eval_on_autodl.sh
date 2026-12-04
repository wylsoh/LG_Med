#!/usr/bin/env bash
# Run real LanGuide + agent-prompt eval on AutoDL (needs GPU + dataset + ckpt).
set -euo pipefail
cd "$(dirname "$0")/.."

echo "Repo: $(pwd)"
echo "Checking dataset / checkpoint…"
test -f ./save_model/medseg.ckpt || { echo "missing ./save_model/medseg.ckpt"; exit 2; }
test -d ../autodl-tmp/data/QaTa-COV19-v2/Test || { echo "missing ../autodl-tmp/data/QaTa-COV19-v2/Test"; exit 2; }
test -f ../autodl-tmp/data/QaTa-COV19-v2/prompt/test.csv || { echo "missing prompt/test.csv"; exit 2; }

LIMIT="${1:-64}"
OUT="${2:-agent_prompt/runs/eval_langguide_smoke.json}"

echo "Smoke / limited run: limit=${LIMIT} out=${OUT}"
python agent_prompt/eval_agent_langguide.py --limit "${LIMIT}" --out "${OUT}" --device cuda

if [[ "${LIMIT}" != "0" ]]; then
  echo
  echo "Full test set (n≈2113) when ready:"
  echo "  python agent_prompt/eval_agent_langguide.py --out agent_prompt/runs/eval_langguide_test.json"
fi
