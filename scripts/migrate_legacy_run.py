#!/usr/bin/env python3
"""Migrate a legacy conditions/ run into lean ``outputs/runs/``.

Example::

  python scripts/migrate_legacy_run.py \\
    experiments/conditions/baseline_qata/runs/20261201_010654_baseline_retrain_20261201_bs32_lr3e-04 \\
    --abbr base_rt --bs 32
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from utils.experiment import (  # noqa: E402
    abbreviate_name,
    short_timestamp,
    update_registry,
    write_run_info,
)


_DICE_RE = re.compile(
    r"epoch[_\-]?(\d+).*?(?:val[-_])?dice[_-]?(\d+\.\d+)", re.IGNORECASE
)


def _parse_ckpt(name: str):
    m = _DICE_RE.search(name)
    if not m:
        return None, None
    return int(m.group(1)), float(m.group(2))


def migrate(src: Path, *, abbr: str, bs: int | None, note: str) -> Path:
    src = src.resolve()
    if not src.is_dir():
        raise FileNotFoundError(src)

    out_root = _REPO / "outputs" / "runs"
    out_root.mkdir(parents=True, exist_ok=True)

    # Prefer original run timestamp from folder name if present
    m = re.match(r"(\d{8})_(\d{6})_", src.name)
    if m:
        # 20261201_010654 → 1201_0106
        ts = m.group(1)[4:] + "_" + m.group(2)[:4]
    else:
        ts = short_timestamp()

    stem = abbreviate_name(abbr)
    parts = [ts, stem]
    if bs is not None and int(bs) != 16:
        parts.append(f"bs{int(bs)}")
    name = "_".join(parts)
    dst = out_root / name
    if dst.exists():
        i = 2
        while (out_root / f"{name}_{i}").exists():
            i += 1
        dst = out_root / f"{name}_{i}"

    (dst / "checkpoints").mkdir(parents=True)
    (dst / "eval").mkdir(parents=True)

    # config / meta / info
    for fname in ("config.yaml", "meta.json", "INFO.txt", "code_version.json"):
        p = src / fname
        if p.is_file():
            shutil.copy2(p, dst / fname)

    # lightning_logs (TB) — copy if present
    for cand in ("lightning_logs", "logs"):
        s = src / cand
        if s.is_dir():
            shutil.copytree(s, dst / cand, dirs_exist_ok=True)

    # checkpoints → lean dice names
    ckpt_dir = src / "checkpoints"
    best_src = None
    best_dice = -1.0
    best_epoch = -1
    renamed = []
    if ckpt_dir.is_dir():
        for ckpt in sorted(ckpt_dir.glob("*.ckpt")):
            ep, dice = _parse_ckpt(ckpt.name)
            if ep is None:
                # skip aliases without an embedded dice score
                continue
            new_name = f"epoch{ep:02d}_dice{dice:.4f}.ckpt"
            dest = dst / "checkpoints" / new_name
            if not dest.exists():
                shutil.copy2(ckpt, dest)
            renamed.append((ckpt.name, new_name))
            if dice > best_dice:
                best_dice = dice
                best_epoch = ep
                best_src = dest
            elif abs(dice - best_dice) < 1e-9:
                best_src = dest

    best_link = None
    save_copy = None
    if best_src is not None:
        best_link = dst / "checkpoints" / "best.ckpt"
        shutil.copy2(best_src, best_link)
        save_root = _REPO / "save_model"
        save_root.mkdir(exist_ok=True)
        save_copy = save_root / f"{stem}_{best_src.name}"
        shutil.copy2(best_src, save_copy)
        alias = save_root / f"{stem}_best.ckpt"
        if alias.exists() or alias.is_symlink():
            alias.unlink()
        alias.symlink_to(save_copy.name)

    # train log if any
    for log_cand in (
        src / "logs" / "train.log",
        _REPO / "log_file" / "train_baseline_retrain_20261201.log",
    ):
        if log_cand.is_file():
            (dst / "logs").mkdir(exist_ok=True)
            shutil.copy2(log_cand, dst / "logs" / "train.log")
            break

    write_run_info(
        dst,
        {
            "run": dst.name,
            "experiment": stem,
            "phase": "train",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "batch_size": bs,
            "migrated_from": str(src),
            "best_ckpt": str(best_src) if best_src else "",
            "val_dice": f"{best_dice:.4f}" if best_dice >= 0 else "",
            "note": note
            or "Migrated from legacy conditions/ layout; lean names, no code_snapshot.",
            "save_model_copy": str(save_copy) if save_copy else "",
        },
    )
    meta = {
        "run_name": dst.name,
        "migrated_from": str(src),
        "best_epoch": best_epoch if best_epoch >= 0 else None,
        "best_val_dice": best_dice if best_dice >= 0 else None,
        "renamed_ckpts": renamed,
        "migrated_at": datetime.now().isoformat(timespec="seconds"),
    }
    (dst / "migrate.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    update_registry(_REPO)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path, help="legacy run directory")
    ap.add_argument("--abbr", default="base_rt", help="short experiment stem")
    ap.add_argument("--bs", type=int, default=None, help="batch size tag if ≠16")
    ap.add_argument("--note", default="", help="INFO note")
    ap.add_argument(
        "--leave-src",
        action="store_true",
        help="do not write a MIGRATED.txt pointer in the old run",
    )
    args = ap.parse_args()
    dst = migrate(args.src, abbr=args.abbr, bs=args.bs, note=args.note)
    if not args.leave_src:
        (args.src / "MIGRATED.txt").write_text(
            f"Migrated to {dst}\n", encoding="utf-8"
        )
    print(f"[migrate] {args.src} -> {dst}")
    print(f"[migrate] TensorBoard: tensorboard --logdir {dst}/lightning_logs --port 6006")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
