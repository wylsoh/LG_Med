#!/usr/bin/env python3
"""Deprecated: old conditions/ + code_snapshot seeder.

New runs go to ``outputs/runs/`` via ``train.py`` / ``evaluate.py``.
Historical buckets remain under ``experiments/conditions/`` (read-only).
"""

from __future__ import annotations

import sys


def main() -> int:
    print(
        "init_experiment_conditions.py is deprecated.\n"
        "Use: python train.py --config ./config/training.yaml\n"
        "Runs land in outputs/runs/; see experiments/EXPERIMENT_NAMING.md",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
