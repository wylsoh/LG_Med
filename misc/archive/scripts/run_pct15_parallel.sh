#!/usr/bin/env bash
# Paper-comparable 15% matrix — thin wrapper.
# Active jobs started with the previous full script keep running; new launches use launch_matrix.
# Usage: bash scripts/run_pct15_parallel.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec bash "$SCRIPT_DIR/launch_matrix.sh" --preset paper15 --parallel
