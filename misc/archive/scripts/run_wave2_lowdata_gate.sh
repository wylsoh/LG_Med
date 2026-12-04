#!/usr/bin/env bash
# After Wave1 gran_*_pct25 metrics exist: decide stage4_pct25 + winner pct50; run CXAS lung gate.
# Usage: bash scripts/run_wave2_lowdata_gate.sh
# Env: FORCE_WAVE2=1 to train even if gate fails; SKIP_TRAIN=1 metrics/docs only; SKIP_CXAS=1
set -euo pipefail
cd "$(dirname "$0")/.."

LOG_DIR=outputs/matrix_logs
mkdir -p "$LOG_DIR" outputs/samples/cxas_lung_gate
LOG="$LOG_DIR/wave2_lowdata_gate.log"
DEC="$LOG_DIR/wave2_gate_decision.json"

python3 - <<'PY' | tee "$LOG"
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(".")
RUNS = Path("outputs/runs")

def load_dice(abbr: str):
    paths = sorted(RUNS.glob(f"*_{abbr}/eval/metrics.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not paths:
        return None, None
    d = json.loads(paths[0].read_text())
    m = d.get("test_metrics") or {}
    return m.get("test_dice"), paths[0]

need = ["gran_notext_pct25", "gran_loc_pct25", "gran_full_pct25"]
dices = {}
paths = {}
missing = []
for a in need:
    dice, p = load_dice(a)
    dices[a] = dice
    paths[a] = str(p) if p else None
    if dice is None:
        missing.append(a)

base25, _ = load_dice("base_pct25")
# anchors from RESULTS if run metrics missing naming
if base25 is None:
    base25 = 0.8963

# 100% reference gaps (4080 numbers from RESULTS §8.2)
ref100 = {
    "gran_notext": 0.8756,
    "gran_loc": 0.9092,
    "gran_full": 0.9085,
}
gap100 = ref100["gran_loc"] - ref100["gran_notext"]  # ~0.0336

out = {
    "finished_at": datetime.now().isoformat(timespec="seconds"),
    "missing": missing,
    "dices": dices,
    "paths": paths,
    "base_pct25": base25,
    "gap100_loc_minus_notext": gap100,
}

if missing:
    out["pass"] = False
    out["reason"] = f"missing metrics: {missing}"
    out["actions"] = []
    Path("outputs/matrix_logs/wave2_gate_decision.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    raise SystemExit(2)

gap25 = dices["gran_loc_pct25"] - dices["gran_notext_pct25"]
delta_loc_vs_base = dices["gran_loc_pct25"] - base25
delta_full_vs_base = dices["gran_full_pct25"] - base25

# Gate: gap enlarged OR loc/full beat base by ~0.005
pass_gap = gap25 > gap100 + 0.005
pass_base = max(delta_loc_vs_base, delta_full_vs_base) >= 0.005
passed = bool(pass_gap or pass_base)

# Winner for pct50: max Δ vs notext among loc/full
winner = "gran_loc" if dices["gran_loc_pct25"] >= dices["gran_full_pct25"] else "gran_full"
# Prefer whoever beats base more if close
if abs(dices["gran_loc_pct25"] - dices["gran_full_pct25"]) < 0.002:
    winner = "gran_loc" if delta_loc_vs_base >= delta_full_vs_base else "gran_full"

actions = []
if passed:
    actions.append("stage4_pct25")
    actions.append(f"{winner}_pct50")
else:
    actions.append("skip_prompt_side_pct")
    actions.append("prefer_stage4_or_prompt_safety")

out.update(
    {
        "gap25_loc_minus_notext": gap25,
        "delta_loc_vs_base": delta_loc_vs_base,
        "delta_full_vs_base": delta_full_vs_base,
        "pass_gap": pass_gap,
        "pass_base": pass_base,
        "pass": passed,
        "winner": winner,
        "actions": actions,
        "reason": (
            f"gap25={gap25:.4f} vs gap100={gap100:.4f}; "
            f"Δloc_base={delta_loc_vs_base:.4f}; Δfull_base={delta_full_vs_base:.4f}"
        ),
    }
)
Path("outputs/matrix_logs/wave2_gate_decision.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
print("PASS" if passed else "FAIL", "-", out["reason"])
PY

PASS_FLAG=$(python3 -c 'import json; print("1" if json.load(open("outputs/matrix_logs/wave2_gate_decision.json"))["pass"] else "0")')
WINNER=$(python3 -c 'import json; print(json.load(open("outputs/matrix_logs/wave2_gate_decision.json")).get("winner") or "gran_loc")')

if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
  if [[ "$PASS_FLAG" == "1" || "${FORCE_WAVE2:-0}" == "1" ]]; then
    echo "======== WAVE2 TRAIN stage4_pct25 ========" | tee -a "$LOG"
    if ! ls -1dt outputs/runs/*_stage4_pct25/eval/metrics.json >/dev/null 2>&1; then
      python -u train.py --config ./config/training_stage4.yaml \
        --exp_name stage4_pct25 --train_data_pct 25 --subset_seed 42 --no_log_val_images \
        2>&1 | tee -a "$LOG_DIR/stage4_pct25.log" | tee -a "$LOG"
      RUN_DIR=$(ls -1dt outputs/runs/*_stage4_pct25 outputs/runs/*_stage4_pct25_* 2>/dev/null | head -1 || true)
      if [[ -z "$RUN_DIR" || ! -d "$RUN_DIR" ]]; then
        BEST_LINE=$(grep -oP '\[exp\] best = \K.*' "$LOG_DIR/stage4_pct25.log" | tail -1 || true)
        [[ -n "$BEST_LINE" ]] && RUN_DIR=$(dirname "$(dirname "$BEST_LINE")")
      fi
      BEST="$RUN_DIR/checkpoints/best.ckpt"
      [[ -f "$BEST" ]] || BEST=$(ls -1t "$RUN_DIR"/checkpoints/epoch*.ckpt 2>/dev/null | head -1)
      mkdir -p "$RUN_DIR/eval"
      python -u evaluate.py --config ./config/training_stage4.yaml --ckpt "$BEST" \
        2>&1 | tee "$RUN_DIR/eval/evaluate.log" | tee -a "$LOG"
      python3 - "$RUN_DIR" "$BEST" <<'PY'
import json, re, sys
from datetime import datetime
from pathlib import Path
run_dir, best = sys.argv[1:3]
text = (Path(run_dir) / "eval" / "evaluate.log").read_text(encoding="utf-8", errors="replace")
m = re.search(r"\{[^{}]*'test_loss'[^{}]*'test_acc'[^{}]*'test_dice'[^{}]*'test_MIoU'[^{}]*\}", text)
metrics = {}
if m:
    metrics = {k: float(v) for k, v in eval(m.group(0), {"__builtins__": {}}).items()}
out = {
    "finished_at": datetime.now().isoformat(timespec="seconds"),
    "abbr": "stage4_pct25",
    "train_data_pct": 25,
    "subset_seed": 42,
    "ckpt": best,
    "n_test": 2113,
    "test_metrics": metrics,
}
(Path(run_dir) / "eval" / "metrics.json").write_text(json.dumps(out, indent=2))
print("Wrote", Path(run_dir) / "eval" / "metrics.json", metrics)
PY
    else
      echo "[skip] stage4_pct25 already has metrics" | tee -a "$LOG"
    fi

    echo "======== WAVE2 TRAIN ${WINNER}_pct50 ========" | tee -a "$LOG"
    bash scripts/run_gran_pct.sh 50 "${WINNER#gran_}" 2>&1 | tee -a "$LOG"
  else
    echo "[gate FAIL] skip stage4/winner pct50 (set FORCE_WAVE2=1 to override)" | tee -a "$LOG"
  fi
fi

if [[ "${SKIP_CXAS:-0}" != "1" ]]; then
  echo "======== CXAS lung gate on pct25 ckpts ========" | tee -a "$LOG"
  for pair in "save_model/base_pct25_best.ckpt:config/training.yaml:base_pct25" \
              "save_model/rich_pct25_best.ckpt:config/training_rich.yaml:rich_pct25"; do
    IFS=: read -r ckpt cfg tag <<<"$pair"
    if [[ -f "$ckpt" ]]; then
      python -u scripts/eval_cxas_lung_gate.py --ckpt "$ckpt" --config "$cfg" --tag "$tag" \
        2>&1 | tee -a "$LOG_DIR/cxas_gate_${tag}.log" | tee -a "$LOG" || true
    else
      echo "[warn] missing $ckpt" | tee -a "$LOG"
    fi
  done
  # Best Wave1 ckpt if present
  BEST_WAVE=$(python3 - <<'PY'
import json
from pathlib import Path
d=json.load(open("outputs/matrix_logs/wave2_gate_decision.json"))
w=d.get("winner") or "gran_loc"
abbr=f"{w}_pct25"
paths=sorted(Path("outputs/runs").glob(f"*_{abbr}/eval/metrics.json"), key=lambda p:p.stat().st_mtime, reverse=True)
if not paths:
    print("")
else:
    m=json.loads(paths[0].read_text())
    print(m.get("ckpt") or "")
PY
)
  if [[ -n "$BEST_WAVE" && -f "$BEST_WAVE" ]]; then
    WIN_CFG="config/training_${WINNER}.yaml"
    [[ -f "$WIN_CFG" ]] || WIN_CFG="config/training_gran_loc.yaml"
    python -u scripts/eval_cxas_lung_gate.py --ckpt "$BEST_WAVE" --config "$WIN_CFG" --tag "${WINNER}_pct25" \
      2>&1 | tee -a "$LOG" || true
  fi
fi

echo "[wave2] done → $DEC" | tee -a "$LOG"
