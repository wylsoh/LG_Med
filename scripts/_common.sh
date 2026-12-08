#!/usr/bin/env bash
# Shared helpers for train/eval queue scripts. Source from repo scripts:
#   source "$(dirname "$0")/_common.sh"
# Expects caller already `cd` to repo root OR call lg_med_cd_root first.

lg_med_cd_root() {
  local here
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  cd "$here"
}

LOG_DIR="${LOG_DIR:-outputs/matrix_logs}"
MEM_PER_JOB_MIB="${MEM_PER_JOB_MIB:-10000}"
MAX_PARALLEL="${MAX_PARALLEL:-4}"
DISK_MIN_GIB="${DISK_MIN_GIB:-2}"
SUBSET_SEED="${SUBSET_SEED:-42}"
DISK_PATH="${DISK_PATH:-/root/autodl-tmp}"

lg_med_gpu_free() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '
}

lg_med_gpu_used() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '
}

lg_med_disk_free_gib() {
  df -BG "$DISK_PATH" 2>/dev/null | awk 'NR==2{gsub(/G/,"",$4); print $4}'
}

lg_med_live_apps() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l | tr -d ' '
}

lg_med_has_metrics() {
  local abbr="$1" f
  # Prefer exact ..._${abbr}/ then ..._${abbr}_*/ (avoids pct15 matching pct15_rerun via loose globs)
  f=$(ls -1dt outputs/runs/*_"${abbr}"/eval/metrics.json 2>/dev/null | head -1 || true)
  if [[ -z "$f" ]]; then
    f=$(ls -1dt outputs/runs/*_"${abbr}"_*/eval/metrics.json 2>/dev/null | head -1 || true)
  fi
  [[ -n "$f" ]] || return 1
  python3 - "$f" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
sys.exit(0 if (d.get("test_metrics") or {}).get("test_dice") is not None else 1)
PY
}

lg_med_resolve_run() {
  local abbr="$1" log="${2:-}" candidate best_line
  candidate=$(ls -1dt outputs/runs/*_"${abbr}" outputs/runs/*_"${abbr}"_* 2>/dev/null | head -1 || true)
  if [[ -n "$candidate" && -d "$candidate/checkpoints" ]]; then
    if ls "$candidate"/checkpoints/*.ckpt >/dev/null 2>&1; then
      echo "$candidate"
      return 0
    fi
  fi
  if [[ -n "$log" && -f "$log" ]]; then
    best_line=$(grep -oP '\[exp\] best = \K.*' "$log" 2>/dev/null | tail -1 || true)
    if [[ -n "$best_line" && -f "$best_line" ]]; then
      echo "$(dirname "$(dirname "$best_line")")"
      return 0
    fi
    candidate=$(grep -oP '\[exp\] artifacts under \K.*' "$log" 2>/dev/null | tail -1 || true)
    if [[ -n "$candidate" && -d "$candidate" ]]; then
      echo "$candidate"
      return 0
    fi
  fi
  return 1
}

lg_med_ckpt_ok() {
  # Reject missing / broken / truncated torch zip checkpoints (<1MB or no PK header).
  local f="$1"
  [[ -e "$f" && -f "$f" ]] || return 1
  local sz
  sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
  [[ "$sz" -gt 1000000 ]] || return 1
  # torch.save zip starts with PK
  local magic
  magic=$(head -c 2 "$f" 2>/dev/null || true)
  [[ "$magic" == "PK" ]] || return 1
  return 0
}

lg_med_best_ckpt() {
  local run_dir="$1" best
  best="$run_dir/checkpoints/best.ckpt"
  if lg_med_ckpt_ok "$best"; then
    echo "$best"
    return 0
  fi
  # Prefer newest epoch*.ckpt that validates
  while IFS= read -r best; do
    [[ -n "$best" ]] || continue
    if lg_med_ckpt_ok "$best"; then
      echo "$best"
      return 0
    fi
  done < <(ls -1t "$run_dir"/checkpoints/epoch*.ckpt 2>/dev/null || true)
  return 1
}

lg_med_lock_acquire() {
  # Usage: lg_med_lock_acquire <abbr> → sets LOCK_FILE, OWN_LOCK
  local abbr="$1"
  LOCK_FILE="$LOG_DIR/${abbr}.lock"
  OWN_LOCK=0
  mkdir -p "$LOG_DIR"
  while [[ -f "$LOCK_FILE" ]]; do
    local lock_pid
    lock_pid=$(awk -F= '/^pid=/{print $2}' "$LOCK_FILE" 2>/dev/null | head -1 || true)
    if [[ -n "${lock_pid:-}" ]] && ! kill -0 "$lock_pid" 2>/dev/null; then
      echo "[lock] stale $LOCK_FILE (pid $lock_pid dead) — removing"
      rm -f "$LOCK_FILE"
      break
    fi
    if [[ -n "${lock_pid:-}" && ("$lock_pid" == "$$" || "$lock_pid" == "${BASHPID:-}") ]]; then
      break
    fi
    if lg_med_has_metrics "$abbr"; then
      echo "[skip] $abbr metrics appeared while waiting on lock"
      return 1
    fi
    echo "[wait] $abbr locked (pid=${lock_pid:-?}) — sleep 30s"
    sleep 30
  done
  if [[ ! -f "$LOCK_FILE" ]]; then
    echo "pid=${BASHPID:-$$}" > "$LOCK_FILE"
    echo "abbr=$abbr" >> "$LOCK_FILE"
    OWN_LOCK=1
    trap '[[ ${OWN_LOCK:-0} -eq 1 ]] && rm -f "'"$LOCK_FILE"'"' EXIT
  fi
  return 0
}

lg_med_lock_release() {
  if [[ "${OWN_LOCK:-0}" -eq 1 && -n "${LOCK_FILE:-}" ]]; then
    rm -f "$LOCK_FILE"
    OWN_LOCK=0
  fi
}

lg_med_active_locks() {
  # Count live locks matching glob under LOG_DIR (default: all *.lock)
  local pattern="${1:-*.lock}" n=0 lock pid
  shopt -s nullglob
  for lock in "$LOG_DIR"/$pattern; do
    [[ -f "$lock" ]] || continue
    pid=$(awk -F= '/^pid=/{print $2}' "$lock" 2>/dev/null | head -1 || true)
    if [[ -n "${pid:-}" ]] && kill -0 "$pid" 2>/dev/null; then
      n=$((n + 1))
    elif [[ -z "${pid:-}" ]]; then
      n=$((n + 1))
    else
      rm -f "$lock"
    fi
  done
  shopt -u nullglob
  echo "$n"
}

lg_med_wait_slot() {
  # Wait until free VRAM + disk + our lock budget allow one more job.
  # Do NOT gate on total compute-apps — other queues may already be using the GPU;
  # packing is decided by free MiB (and this queue's MAX_PARALLEL locks).
  local lock_glob="${1:-*.lock}"
  while true; do
    local free disk n live
    free=$(lg_med_gpu_free)
    disk=$(lg_med_disk_free_gib)
    n=$(lg_med_active_locks "$lock_glob")
    live=$(lg_med_live_apps)
    if [[ "$n" -lt "$MAX_PARALLEL" \
          && "$free" -ge "$MEM_PER_JOB_MIB" && "${disk:-0}" -ge "$DISK_MIN_GIB" ]]; then
      return 0
    fi
    echo "[wait] free=${free}MiB disk=${disk:-?}G locks=$n/$MAX_PARALLEL apps=$live need=${MEM_PER_JOB_MIB}MiB"
    sleep 40
  done
}

lg_med_wait_gpu_idle() {
  if [[ "${WAIT_GPU:-0}" != "1" ]]; then
    return 0
  fi
  echo "[wait] waiting for GPU memory < 1000MiB ..."
  while true; do
    local used
    used=$(lg_med_gpu_used)
    if [[ "${used:-99999}" -lt 1000 ]]; then
      echo "[wait] GPU free (${used} MiB)"
      return 0
    fi
    sleep 60
  done
}

lg_med_write_metrics() {
  # Args: run_dir abbr best cfg pct [protocol] [extra_json_kv as python dict literal optional]
  local run_dir="$1" abbr="$2" best="$3" cfg="$4" pct="$5"
  local protocol="${6:-retrain_pct}"
  python3 - "$run_dir" "$abbr" "$best" "$cfg" "$pct" "$SUBSET_SEED" "$protocol" <<'PY'
import json, re, sys
from datetime import datetime
from pathlib import Path
run_dir, abbr, best, cfg, pct, seed, protocol = sys.argv[1:8]
text = (Path(run_dir) / "eval" / "evaluate.log").read_text(encoding="utf-8", errors="replace")
m = re.search(
    r"\{[^{}]*'test_loss'[^{}]*'test_acc'[^{}]*'test_dice'[^{}]*'test_MIoU'[^{}]*\}",
    text,
)
metrics = {}
if m:
    d = eval(m.group(0), {"__builtins__": {}})  # noqa: S307
    metrics = {k: float(v) for k, v in d.items()}
else:
    for key in ("test_acc", "test_dice", "test_MIoU", "test_loss"):
        mm = re.search(rf"{key}\s+([0-9.]+)", text)
        if mm:
            metrics[key] = float(mm.group(1))
out = {
    "finished_at": datetime.now().isoformat(timespec="seconds"),
    "abbr": abbr,
    "train_data_pct": int(pct),
    "subset_seed": int(seed),
    "ckpt": best,
    "config": cfg,
    "n_test": 2113,
    "test_metrics": metrics,
    "protocol": protocol,
}
path = Path(run_dir) / "eval" / "metrics.json"
path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("Wrote", path, metrics)
PY
}

lg_med_prune_epochs() {
  local abbr="$1" run
  run=$(ls -1dt outputs/runs/*_"${abbr}" outputs/runs/*_"${abbr}"_* 2>/dev/null | head -1 || true)
  [[ -n "$run" && -d "$run/checkpoints" ]] || return 0
  python3 - "$run" <<'PY'
from pathlib import Path
import sys
ckpt = Path(sys.argv[1]) / "checkpoints"
best = ckpt / "best.ckpt"
best_real = best.resolve() if best.exists() else None
for e in ckpt.glob("epoch*.ckpt"):
    if best_real and e.resolve() == best_real:
        continue
    e.unlink(missing_ok=True)
PY
}

lg_med_train_eval() {
  # Train (unless metrics/ckpt exist) + evaluate + write metrics.json
  # Args: abbr cfg pct [protocol]
  local abbr="$1" cfg="$2" pct="$3"
  local protocol="${4:-retrain_pct}"
  local log="$LOG_DIR/${abbr}.log"
  mkdir -p "$LOG_DIR" save_model

  if lg_med_has_metrics "$abbr"; then
    echo "[skip] $abbr already has metrics"
    return 0
  fi
  if ! lg_med_lock_acquire "$abbr"; then
    return 0
  fi
  if lg_med_has_metrics "$abbr"; then
    lg_med_lock_release
    echo "[skip] $abbr finished by peer"
    return 0
  fi

  local run_dir="" best=""
  if run_dir=$(lg_med_resolve_run "$abbr" "$log"); then
    best=$(lg_med_best_ckpt "$run_dir" || true)
  fi

  if [[ -z "${best:-}" ]]; then
    lg_med_wait_gpu_idle
    echo "======== TRAIN $abbr pct=$pct $(date -Iseconds) ========" | tee "$log"
    python -u train.py --config "$cfg" --exp_name "$abbr" \
      --train_data_pct "$pct" --subset_seed "$SUBSET_SEED" --no_log_val_images \
      2>&1 | tee -a "$log"
    local train_rc=${PIPESTATUS[0]}
    if [[ "$train_rc" -ne 0 ]]; then
      echo "ERROR: train failed rc=$train_rc for $abbr" >&2
      lg_med_lock_release
      return "$train_rc"
    fi
    run_dir=$(lg_med_resolve_run "$abbr" "$log" || true)
    if [[ -z "$run_dir" || ! -d "$run_dir" ]]; then
      echo "ERROR: no run_dir for $abbr" >&2
      lg_med_lock_release
      return 1
    fi
    best=$(lg_med_best_ckpt "$run_dir" || true)
    if [[ -z "${best:-}" ]]; then
      echo "ERROR: no valid ckpt in $run_dir (missing/truncated)" >&2
      lg_med_lock_release
      return 1
    fi
  else
    echo "[resume] $abbr skip train → $run_dir" | tee -a "$log"
  fi

  ln -sfn "$(realpath "$best")" "save_model/${abbr}_best.ckpt"
  if lg_med_has_metrics "$abbr"; then
    lg_med_lock_release
    echo "[skip-eval] $abbr"
    return 0
  fi
  echo "======== EVAL $abbr ========" | tee -a "$log"
  mkdir -p "$run_dir/eval"
  python -u evaluate.py --config "$cfg" --ckpt "$best" \
    2>&1 | tee "$run_dir/eval/evaluate.log" | tee -a "$log"
  local eval_rc=${PIPESTATUS[0]}
  if [[ "$eval_rc" -ne 0 ]]; then
    echo "ERROR: eval failed rc=$eval_rc for $abbr" >&2
    rm -f "$run_dir/eval/metrics.json"  # avoid empty metrics skipping future work incorrectly
    lg_med_lock_release
    return "$eval_rc"
  fi
  lg_med_write_metrics "$run_dir" "$abbr" "$best" "$cfg" "$pct" "$protocol"
  # Refuse "success" with empty parsed metrics
  if ! lg_med_has_metrics "$abbr"; then
    echo "ERROR: eval produced no test_dice for $abbr" >&2
    rm -f "$run_dir/eval/metrics.json"
    lg_med_lock_release
    return 1
  fi
  lg_med_prune_epochs "$abbr"
  lg_med_lock_release
  echo "[done] $abbr $(date -Iseconds)" | tee -a "$log"
}
