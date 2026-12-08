#!/usr/bin/env python3
"""Persistent experiment supervisor: keep the 4090 busy with pending jobs.

- Polls GPU free memory + compute-app count every POLL_SEC
- Launches up to MAX_PARALLEL train jobs when VRAM allows
- After each train finishes, runs QaTa location eval → result JSON
- Skips jobs that already have results or an active matching train
- Heartbeat + state in outputs/matrix_logs/watch_exp_queue.*

Usage:
  nohup python -u scripts/watch_exp_queue.py >> outputs/matrix_logs/watch_exp_queue.log 2>&1 &
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

LOG = ROOT / "outputs" / "matrix_logs" / "watch_exp_queue.log"
STATE = ROOT / "outputs" / "matrix_logs" / "watch_exp_queue_state.json"
PIDFILE = ROOT / "outputs" / "matrix_logs" / "watch_exp_queue.pid"

MAX_PARALLEL = int(os.environ.get("MAX_PARALLEL", "2"))
MEM_PER_JOB = int(os.environ.get("MEM_PER_JOB_MIB", "10000"))
POLL_SEC = int(os.environ.get("POLL_SEC", "30"))
SETTLE_SEC = int(os.environ.get("SETTLE_SEC", "45"))


@dataclass
class Job:
    tag: str
    cfg: str
    out_json: str


# Ordered remaining work (already-done tags are skipped automatically)
QUEUE: List[Job] = [
    Job("exp1d_fullmix", "./config/training_exp1d_fullmix.yaml", "experiments/exp1_results/exp1d_fullmix.json"),
    Job("exp2_a3_stat_shuffle", "./config/training_exp2_a3_stat_shuffle.yaml", "experiments/exp2_results/exp2_a3_stat_shuffle.json"),
    Job("exp3_mix05", "./config/training_exp3_mix05.yaml", "experiments/exp3_results/exp3_mix05.json"),
    Job("exp3_mix15", "./config/training_exp3_mix15.yaml", "experiments/exp3_results/exp3_mix15.json"),
    Job("exp3_mix25", "./config/training_exp3_mix25.yaml", "experiments/exp3_results/exp3_mix25.json"),
    # Exp3b · focused suite at refer_mix_ratio=0.15 (after ratio sweep)
    Job("exp3_mix15_synth", "./config/training_exp3_mix15_synth.yaml", "experiments/exp3_results/exp3_mix15_synth.json"),
    Job("exp3_mix15_seed17", "./config/training_exp3_mix15_seed17.yaml", "experiments/exp3_results/exp3_mix15_seed17.json"),
    Job("exp3_mix15_seed123", "./config/training_exp3_mix15_seed123.yaml", "experiments/exp3_results/exp3_mix15_seed123.json"),
    Job("exp3_mix15_ref2k", "./config/training_exp3_mix15_ref2k.yaml", "experiments/exp3_results/exp3_mix15_ref2k.json"),
    Job("exp3_mix15_fullmix_text", "./config/training_exp3_mix15_fullmix_text.yaml", "experiments/exp3_results/exp3_mix15_fullmix_text.json"),
    Job("exp4_d2", "./config/training_exp4_d2.yaml", "experiments/exp4_results/exp4_d2.json"),
    Job("exp4_d3_skipfuse", "./config/training_exp4_d3_skipfuse.yaml", "experiments/exp4_results/exp4_d3_skipfuse.json"),
    Job("exp4_d3_skipfuse_bias", "./config/training_exp4_d3_skipfuse_bias.yaml", "experiments/exp4_results/exp4_d3_skipfuse_bias.json"),
]


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%F %T')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def sh(cmd: str, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, text=True, capture_output=True, check=check)


def free_mib() -> int:
    out = sh(
        "nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits"
    ).stdout.strip()
    try:
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


def gpu_apps() -> List[int]:
    out = sh(
        "nvidia-smi --query-compute-apps=pid --format=csv,noheader"
    ).stdout.strip()
    pids = []
    for line in out.splitlines():
        line = line.strip()
        if line.isdigit():
            pids.append(int(line))
    return pids


def n_gpu_jobs() -> int:
    return len(gpu_apps())


def pgrep_cfg(cfg: str) -> Optional[int]:
    """Return main train PID for this config if running (exclude dataloader kids)."""
    # Main process: PPID is not another train.py
    out = sh(f"pgrep -f '[p]ython -u train.py --config {cfg}'").stdout.strip()
    for pid_s in out.splitlines():
        if not pid_s.isdigit():
            continue
        pid = int(pid_s)
        try:
            ppid = int(Path(f"/proc/{pid}/stat").read_text().split()[3])
            parent_cmd = Path(f"/proc/{ppid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
        except Exception:
            continue
        if "train.py" not in parent_cmd:
            return pid
    return None


def ensure_refcoco_link() -> None:
    man = Path("/root/autodl-tmp/refer_data/mix_pack_refcoco/manifest.jsonl")
    if not man.is_file():
        return
    link_dir = Path("data/refer_mix")
    link_dir.mkdir(parents=True, exist_ok=True)
    target = link_dir / "manifest.jsonl"
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(man)


def find_ckpt(tag: str) -> Optional[Path]:
    link = Path(f"save_model/{tag}_best.ckpt")
    if link.exists() or link.is_symlink():
        return Path(os.path.realpath(link))
    runs = sorted(Path("outputs/runs").glob(f"*_{tag}*"), key=lambda p: p.stat().st_mtime, reverse=True)
    for run in runs:
        best = run / "checkpoints" / "best.ckpt"
        if best.exists():
            return best.resolve()
        epochs = sorted((run / "checkpoints").glob("epoch*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if epochs:
            return epochs[0].resolve()
    return None


def eval_job(job: Job, ckpt: Path) -> None:
    log_path = Path(f"outputs/matrix_logs/{job.tag}.nohup")
    tmp = Path(f"/tmp/{job.tag}_fam.json")
    cmd = (
        f"python -u scripts/eval_exp1_families.py --config {job.cfg} --ckpt {ckpt} "
        f"--families location --neg_eval_n 0 --out_json {tmp}"
    )
    log(f"EVAL {job.tag}")
    with log_path.open("a") as f:
        f.write(f"\n===== EVAL {job.tag} {datetime.now()} =====\n")
        proc = subprocess.run(cmd, shell=True, text=True, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode != 0 or not tmp.exists():
        log(f"EVAL FAIL {job.tag} rc={proc.returncode}")
        return
    fam = json.loads(tmp.read_text())
    loc = (fam.get("by_family") or {}).get("location") or {}
    if job.tag.startswith("exp1"):
        payload = fam
    else:
        payload = {
            "exp": job.tag,
            "ckpt": str(ckpt),
            "config": job.cfg,
            "test_metrics": {
                "acc": loc.get("acc"),
                "dice": loc.get("dice"),
                "jaccard": loc.get("jaccard"),
                "hd95": loc.get("hd95"),
                "n": loc.get("n"),
            },
        }
    Path(job.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(job.out_json).write_text(json.dumps(payload, indent=2))
    log(f"WROTE {job.out_json} dice={loc.get('dice')}")


# Active background train handles: tag -> Popen
ACTIVE: Dict[str, subprocess.Popen] = {}
# tag -> consecutive fail count / last fail time (avoid relaunch storms)
FAIL_COUNT: Dict[str, int] = {}
FAIL_COOLDOWN_SEC = int(os.environ.get("FAIL_COOLDOWN_SEC", "1800"))
MAX_FAILS = int(os.environ.get("MAX_FAILS", "3"))
_LAST_FAIL_TS: Dict[str, float] = {}


def launch_train(job: Job) -> None:
    log_path = Path(f"outputs/matrix_logs/{job.tag}.nohup")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as f:
        f.write(f"\n===== TRAIN {job.tag} {datetime.now()} =====\n")
    # Open log for child stdout
    fout = open(log_path, "a")
    proc = subprocess.Popen(
        ["python", "-u", "train.py", "--config", job.cfg, "--no_log_val_images"],
        stdout=fout,
        stderr=subprocess.STDOUT,
        cwd=str(ROOT),
        start_new_session=True,
    )
    ACTIVE[job.tag] = proc
    log(f"LAUNCH {job.tag} pid={proc.pid}")
    time.sleep(SETTLE_SEC)


def reap_finished() -> None:
    done_tags = []
    for tag, proc in list(ACTIVE.items()):
        rc = proc.poll()
        if rc is None:
            continue
        done_tags.append(tag)
        log(f"TRAIN EXIT {tag} rc={rc}")
        job = next(j for j in QUEUE if j.tag == tag)
        if rc != 0:
            FAIL_COUNT[tag] = FAIL_COUNT.get(tag, 0) + 1
            _LAST_FAIL_TS[tag] = time.time()
            log(
                f"TRAIN FAIL {tag} rc={rc} fails={FAIL_COUNT[tag]}/{MAX_FAILS} "
                f"— cooldown {FAIL_COOLDOWN_SEC}s"
            )
            ACTIVE.pop(tag, None)
            continue
        FAIL_COUNT[tag] = 0
        ckpt = find_ckpt(tag)
        if ckpt is None:
            log(f"NO CKPT for {tag}")
            ACTIVE.pop(tag, None)
            continue
        link = Path(f"save_model/{tag}_best.ckpt")
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(ckpt)
        # Eval needs some free memory; wait briefly if dual still packing
        for _ in range(60):
            if free_mib() >= 6000 or n_gpu_jobs() <= 1:
                break
            time.sleep(10)
        try:
            eval_job(job, ckpt)
        except Exception as e:
            log(f"EVAL EXC {tag}: {e}")
        ACTIVE.pop(tag, None)


def pending_jobs() -> List[Job]:
    out = []
    now = time.time()
    for job in QUEUE:
        if Path(job.out_json).exists():
            continue
        if job.tag in ACTIVE and ACTIVE[job.tag].poll() is None:
            continue
        if pgrep_cfg(job.cfg) is not None:
            # externally started (e.g. old suite) — adopt tracking without relaunch
            continue
        nfail = FAIL_COUNT.get(job.tag, 0)
        if nfail >= MAX_FAILS:
            continue
        last = _LAST_FAIL_TS.get(job.tag, 0.0)
        if nfail > 0 and (now - last) < FAIL_COOLDOWN_SEC:
            continue
        out.append(job)
    return out


def adopt_external() -> None:
    """If someone else started a train for a pending job, watch it."""
    for job in QUEUE:
        if Path(job.out_json).exists():
            continue
        if job.tag in ACTIVE:
            continue
        pid = pgrep_cfg(job.cfg)
        if pid is None:
            continue
        # wrap existing PID as completed-when-gone via a dummy wait using poll on /proc
        log(f"ADOPT external {job.tag} pid={pid}")

        class _Ext:
            def __init__(self, pid: int):
                self.pid = pid

            def poll(self):
                return None if Path(f"/proc/{self.pid}").exists() else 0

        ACTIVE[job.tag] = _Ext(pid)  # type: ignore


def write_state() -> None:
    pending = [j.tag for j in pending_jobs()]
    done = [j.tag for j in QUEUE if Path(j.out_json).exists()]
    active = {t: getattr(p, "pid", None) for t, p in ACTIVE.items()}
    STATE.write_text(
        json.dumps(
            {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "free_mib": free_mib(),
                "n_gpu_jobs": n_gpu_jobs(),
                "active": active,
                "done": done,
                "pending": pending,
            },
            indent=2,
        )
    )


def summarize_if_idle() -> None:
    if pending_jobs() or ACTIVE:
        return
    # all queue done once
    flag = ROOT / "outputs" / "matrix_logs" / "watch_queue_all_done.flag"
    if flag.exists():
        return
    log("ALL QUEUE JOBS DONE — summarizing")
    for script in (
        "scripts/summarize_exp2_results.py",
        "scripts/summarize_exp3_results.py",
        "scripts/summarize_exp4_results.py",
        "scripts/summarize_exp5_results.py",
    ):
        if Path(script).exists():
            sh(f"python {script}")
    flag.write_text(datetime.now().isoformat())


def main() -> int:
    # single instance
    if PIDFILE.exists():
        old = PIDFILE.read_text().strip()
        if old.isdigit() and Path(f"/proc/{old}").exists():
            cmd = Path(f"/proc/{old}/cmdline").read_bytes()
            if b"watch_exp_queue" in cmd:
                print(f"already running pid={old}", flush=True)
                return 0
    PIDFILE.write_text(str(os.getpid()))

    def _cleanup(*_):
        try:
            PIDFILE.unlink()
        except Exception:
            pass
        sys.exit(0)

    signal.signal(signal.SIGTERM, _cleanup)
    signal.signal(signal.SIGINT, _cleanup)

    ensure_refcoco_link()
    log(
        f"WATCH start MAX_PARALLEL={MAX_PARALLEL} MEM_PER_JOB={MEM_PER_JOB} "
        f"POLL={POLL_SEC}s pid={os.getpid()}"
    )

    while True:
        try:
            adopt_external()
            reap_finished()
            # fill slots
            while True:
                n = n_gpu_jobs()
                # also count ACTIVE not yet on GPU
                n_active = sum(1 for p in ACTIVE.values() if p.poll() is None)
                slots = max(n, n_active)
                free = free_mib()
                todos = pending_jobs()
                if not todos:
                    break
                if slots >= MAX_PARALLEL:
                    break
                if free < MEM_PER_JOB:
                    break
                job = todos[0]
                launch_train(job)
            write_state()
            summarize_if_idle()
            # heartbeat every poll
            log(
                f"HB free={free_mib()}MiB gpu_jobs={n_gpu_jobs()} "
                f"active={list(ACTIVE)} pending={[j.tag for j in pending_jobs()]}"
            )
        except Exception as e:
            log(f"LOOP EXC: {e}")
        time.sleep(POLL_SEC)


if __name__ == "__main__":
    raise SystemExit(main())
