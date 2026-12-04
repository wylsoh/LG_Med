#!/usr/bin/env bash
# Parallel matrix with a hard concurrency cap (flock slots).
# Env: MAX_PARALLEL (default 3), STAGGER_SEC (default 5), ONLY_VARIANT, ONLY_PCT
set -euo pipefail
cd "$(dirname "$0")/.."
MAX_PARALLEL="${MAX_PARALLEL:-3}"
STAGGER_SEC="${STAGGER_SEC:-5}"
ONLY_VARIANT="${ONLY_VARIANT:-}"
ONLY_PCT="${ONLY_PCT:-}"
LOG_DIR=outputs/matrix_logs
mkdir -p "$LOG_DIR" /tmp/pct_matrix_slots
rm -f /tmp/pct_matrix_slots/slot_*

cells=()
for v in base rich ssl; do
  [[ -n "$ONLY_VARIANT" && "$v" != "$ONLY_VARIANT" ]] && continue
  for p in 25 50 100; do
    [[ -n "$ONLY_PCT" && "$p" != "$ONLY_PCT" ]] && continue
    cells+=("$v $p")
  done
done

echo "Planning ${#cells[@]} cells; max parallel=$MAX_PARALLEL"
pids=()
for cell in "${cells[@]}"; do
  set -- $cell
  v=$1; p=$2
  abbr="${v}_pct${p}"

  # Acquire a free slot (0..MAX_PARALLEL-1)
  while true; do
    got=""
    for ((i=0; i<MAX_PARALLEL; i++)); do
      slot="/tmp/pct_matrix_slots/slot_$i"
      if ( set -o noclobber; echo $$ > "$slot" ) 2>/dev/null; then
        got=$i
        break
      fi
      # reclaim dead holders
      if [[ -f "$slot" ]]; then
        old=$(cat "$slot" 2>/dev/null || true)
        if [[ -n "$old" ]] && ! kill -0 "$old" 2>/dev/null; then
          rm -f "$slot"
        fi
      fi
    done
    [[ -n "$got" ]] && break
    sleep 5
  done

  echo "[launch] $abbr (slot $got)"
  (
    bash scripts/run_pct_cell.sh "$v" "$p"
    rc=$?
    rm -f "/tmp/pct_matrix_slots/slot_$got"
    exit $rc
  ) > "$LOG_DIR/${abbr}.nohup" 2>&1 &
  echo $! > "$LOG_DIR/${abbr}.pid"
  pids+=("$!")
  sleep "$STAGGER_SEC"
done

fail=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    fail=1
  fi
done
echo "All parallel cells finished (fail=$fail)."
exit $fail
