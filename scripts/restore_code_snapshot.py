#!/usr/bin/env python3
"""Restore repo sources from a run's code_snapshot (dry-run by default).

Example::

  python scripts/restore_code_snapshot.py \\
    experiments/conditions/rich_prompt/runs/<run_dir> --apply
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=str)
    ap.add_argument("--apply", action="store_true", help="actually overwrite files")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    snap = run_dir / "code_snapshot"
    ver = run_dir / "code_version.json"
    if not snap.is_dir():
        raise SystemExit(f"missing {snap}")

    repo = Path(__file__).resolve().parents[1]
    info = {}
    if ver.is_file():
        info = json.loads(ver.read_text(encoding="utf-8"))
        print("snapshot head:", info.get("git_head"))
        print("was dirty:", info.get("git_dirty"))

    files = [p for p in snap.rglob("*") if p.is_file()]
    print(f"{'APPLY' if args.apply else 'DRY-RUN'}: {len(files)} files from {snap}")
    for src in files:
        rel = src.relative_to(snap)
        dst = repo / rel
        print(f"  {rel} -> {dst}")
        if args.apply:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    patch = run_dir / "git_diff.patch"
    if patch.is_file():
        print(f"note: uncommitted diff also saved at {patch} (apply manually if needed)")
    if not args.apply:
        print("re-run with --apply to overwrite working tree")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
