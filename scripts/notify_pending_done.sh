#!/usr/bin/env bash
# Build gran/hier summary and notify via GitHub Issue.
set -euo pipefail
cd "$(dirname "$0")/.."
NEED=(gran_notext gran_natqty gran_loc gran_full hier hiercos)
OUT=$(mktemp)
HOST=$(hostname 2>/dev/null || echo unknown)
{
  echo "LG_Med pending queue finished"
  echo "host: $HOST"
  echo "time: $(date -Is)"
  echo "git:  $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
  echo
  printf '%-14s %8s %8s %8s  %s\n' ID Acc Dice Jaccard run
  for a in "${NEED[@]}"; do
    d=$(ls -1dt outputs/runs/*_"${a}" outputs/runs/*_"${a}"_* 2>/dev/null | head -1 || true)
    if [[ -n "$d" && -f "$d/eval/metrics.json" ]]; then
      python3 - "$d" "$a" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]+"/eval/metrics.json"))
tm=d.get("test_metrics") or {}
print(f"{sys.argv[2]:<14} {tm.get('test_acc',float('nan')):8.4f} {tm.get('test_dice',float('nan')):8.4f} {tm.get('test_MIoU',float('nan')):8.4f}  {sys.argv[1]}")
PY
    else
      printf '%-14s %8s %8s %8s  %s\n' "$a" - - - MISSING
    fi
  done
} | tee "$OUT"

SUBJ="LG_Med experiments done ($HOST)"
NOTIFY_NTFY=0 python3 scripts/notify_https.py --subject "$SUBJ" --body-file "$OUT" \
  || echo "[warn] GitHub notify failed"
rm -f "$OUT"
