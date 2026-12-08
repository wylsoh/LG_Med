#!/usr/bin/env bash
# Exp1 suite — parallel by default (MAX_PARALLEL=2).
# Sequential: MAX_PARALLEL=1 bash scripts/run_exp1_parallel.sh
exec bash "$(dirname "$0")/run_exp1_parallel.sh"
