#!/usr/bin/env bash
# Frozen-ckpt no-text verification (swap text → empty). Reports no_text vs full Dice.
# Usage: bash scripts/run_notext_verify_queue.sh
# Needs ~3–4GB VRAM; waits when free < MEM_NEED_MIB.
set -euo pipefail
cd "$(dirname "$0")/.."
LOG_DIR=outputs/matrix_logs
OUT_ROOT=outputs/samples/text_granularity
mkdir -p "$LOG_DIR" "$OUT_ROOT"
MEM_NEED_MIB="${MEM_NEED_MIB:-4000}"

# tag|config|ckpt
JOBS=(
  "base_pct25|./config/training.yaml|./save_model/base_pct25_best.ckpt"
  "rich_pct25|./config/training_rich.yaml|./save_model/rich_pct25_best.ckpt"
  "gran_loc_pct25|./config/training_gran_loc.yaml|./save_model/gran_loc_pct25_best.ckpt"
  "gran_full_pct25|./config/training_gran_full.yaml|./save_model/gran_full_pct25_best.ckpt"
  "base_pct100|./config/training.yaml|./save_model/base_pct100_best.ckpt"
  "rich_pct100|./config/training_rich.yaml|./save_model/rich_pct100_best.ckpt"
  "gran_loc|./config/training_gran_loc.yaml|./save_model/gran_loc_best.ckpt"
  "gran_full|./config/training_gran_full.yaml|./save_model/gran_full_best.ckpt"
  "gran_notext_pct25|./config/training_gran_no_text.yaml|./save_model/gran_notext_pct25_best.ckpt"
)

gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }

echo "[notext-verify] start $(date -Iseconds)"
SUMMARY="$LOG_DIR/notext_verify_summary.jsonl"
: > "$SUMMARY"

for spec in "${JOBS[@]}"; do
  IFS='|' read -r tag cfg ckpt <<<"$spec"
  out="$OUT_ROOT/${tag}/metrics.json"
  if [[ -f "$out" ]]; then
    # already has no_text key?
    if python3 - "$out" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
s=d.get("summary") or d
# formats: summary.no_text.dice_mean or conditions
ok=False
if isinstance(s, dict):
  if "no_text" in s and (s["no_text"].get("dice_mean") is not None or s["no_text"].get("dice") is not None):
    ok=True
  if "conditions" in d and "no_text" in (d.get("conditions") or {}):
    ok=True
sys.exit(0 if ok else 1)
PY
    then
      echo "[skip] $tag already has no_text metrics"
      continue
    fi
  fi
  if [[ ! -f "$ckpt" && ! -L "$ckpt" ]]; then
    echo "[skip] missing ckpt $ckpt"
    continue
  fi
  # resolve broken symlink
  if [[ -L "$ckpt" && ! -e "$ckpt" ]]; then
    echo "[skip] broken link $ckpt"
    continue
  fi

  while [[ "$(gpu_free)" -lt "$MEM_NEED_MIB" ]]; do
    echo "[wait] free=$(gpu_free)MiB need≥$MEM_NEED_MIB — sleep 45s"
    sleep 45
  done

  echo "[run] $tag free=$(gpu_free)MiB"
  log="$LOG_DIR/notext_verify_${tag}.log"
  python -u scripts/eval_text_granularity.py \
    --config "$cfg" \
    --ckpt "$ckpt" \
    --tag "$tag" \
    --out-dir "$OUT_ROOT" \
    --pairs "full:no_text,location:no_text" \
    --topk 4 \
    2>&1 | tee "$log"

  python3 - "$OUT_ROOT/$tag/metrics.json" "$tag" <<'PY' | tee -a "$SUMMARY"
import json,sys
from pathlib import Path
p,tag=sys.argv[1],sys.argv[2]
d=json.loads(Path(p).read_text())
s=d.get("summary") or {}
def dice(name):
    x=s.get(name) or {}
    return x.get("dice_mean", x.get("dice"))
row={"tag":tag,"no_text":dice("no_text"),"full":dice("full"),"location":dice("location"),
     "delta_full_minus_notext": None}
if row["full"] is not None and row["no_text"] is not None:
    row["delta_full_minus_notext"]=float(row["full"])-float(row["no_text"])
print(json.dumps(row))
PY
done

echo "[notext-verify] DONE $(date -Iseconds)"
echo "---- summary ----"
python3 - <<'PY'
import json
from pathlib import Path
rows=[]
for line in Path("outputs/matrix_logs/notext_verify_summary.jsonl").read_text().splitlines():
    line=line.strip()
    if line.startswith("{"):
        rows.append(json.loads(line))
print(f"{'tag':22s} {'no_text':>8} {'full':>8} {'Δ(full-∅)':>10}")
for r in rows:
    nt,fu,d=r.get("no_text"),r.get("full"),r.get("delta_full_minus_notext")
    print(f"{r['tag']:22s} {nt:8.4f} {fu:8.4f} {d:10.4f}" if nt is not None else r)
PY
