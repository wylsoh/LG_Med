#!/usr/bin/env bash
cd "$(dirname "$0")/.."
echo "=== GPU ==="
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv
echo "=== watcher ==="
if [[ -f outputs/matrix_logs/watch_exp_queue.pid ]]; then
  pid=$(cat outputs/matrix_logs/watch_exp_queue.pid)
  if kill -0 "$pid" 2>/dev/null; then echo "alive pid=$pid"; else echo "DEAD pidfile=$pid"; fi
else echo "no pidfile"; fi
echo "=== state ==="
cat outputs/matrix_logs/watch_exp_queue_state.json 2>/dev/null || echo none
echo "=== last HB ==="
grep HB outputs/matrix_logs/watch_exp_queue.log 2>/dev/null | tail -3
