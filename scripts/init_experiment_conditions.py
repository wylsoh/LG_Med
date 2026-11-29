#!/usr/bin/env python3
"""Seed condition buckets and optionally archive a legacy in-progress run.

Examples::

  python scripts/init_experiment_conditions.py
  python scripts/init_experiment_conditions.py --archive-rich-legacy
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from utils.experiment import (  # noqa: E402
    create_run_dir,
    ensure_condition_readme,
    update_registry,
)


CONDITIONS = {
    "baseline_qata": {
        "description": (
            "Original QaTa LViT three-slot prompts "
            "(Bilateral/Unilateral + count + zones)."
        ),
        "data_ref": {
            "train_csv": "../autodl-tmp/data/QaTa-COV19-v2/prompt/train.csv",
            "test_csv": "../autodl-tmp/data/QaTa-COV19-v2/prompt/test.csv",
            "legacy_ckpt": "./save_model/medseg.ckpt",
        },
    },
    "rich_prompt": {
        "description": (
            "Mask-grounded rich prompts with Focal/Moderate/Extensive + zones "
            "from GT (`data/qata_prompt_enriched/*_rich.csv`)."
        ),
        "data_ref": {
            "train_csv": "./data/qata_prompt_enriched/train_rich.csv",
            "test_csv": "./data/qata_prompt_enriched/test_rich.csv",
            "source_csv": "./data/qata_prompt_enriched/train.csv",
            "legacy_ckpt": "./save_model/medseg_rich.ckpt",
            "config": "./config/training_rich.yaml",
        },
    },
    "mask_classic": {
        "description": (
            "Mask-grounded classic three-slot prompts (no extent adjective). "
            "CSV ready; train when needed."
        ),
        "data_ref": {
            "train_csv": "./data/qata_prompt_enriched/train_classic.csv",
            "test_csv": "./data/qata_prompt_enriched/test_classic.csv",
            "source_csv": "./data/qata_prompt_enriched/train.csv",
        },
    },
    "agent_prompt_eval": {
        "description": (
            "Agent draft/refine prompt evaluation (proxy + real LanGuide Dice). "
            "JSON/logs under agent_prompt/runs/ are indexed here."
        ),
        "data_ref": {
            "summary": "./agent_prompt/runs/EVAL_SUMMARY.md",
            "langguide_full": "./agent_prompt/runs/eval_langguide_test.json",
            "langguide_smoke": "./agent_prompt/runs/eval_langguide_smoke.json",
            "prompt_variants_smoke": "./agent_prompt/runs/eval_prompt_variants_smoke.json",
            "continue": "./agent_prompt/CONTINUE.md",
        },
    },
}


def _link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    try:
        dst.symlink_to(src.resolve())
    except Exception:
        if src.is_file():
            shutil.copy2(src, dst)


def archive_rich_legacy(repo: Path) -> Path:
    """Bundle current rich training artifacts into conditions/rich_prompt/runs/."""
    run_dir = create_run_dir(
        "rich_prompt_legacy_inflight",
        condition="rich_prompt",
        batch_size=16,
        lr=0.0003,
        config_src=str(repo / "config/training_rich.yaml"),
        description=CONDITIONS["rich_prompt"]["description"],
        data_ref=CONDITIONS["rich_prompt"]["data_ref"],
        meta={
            "phase": "train",
            "legacy_import": True,
            "note": (
                "Archived from pre-condition-layout paths "
                "(save_model/medseg_rich.ckpt, log_file/train_rich.log, "
                "lightning_logs/version_7)."
            ),
            "imported_at": datetime.now().isoformat(timespec="seconds"),
        },
        snapshot=True,
        repo_root=repo,
    )

    # copy / link known artifacts
    mapping = [
        (repo / "save_model" / "medseg_rich.ckpt", run_dir / "checkpoints" / "medseg_rich.ckpt"),
        (repo / "log_file" / "train_rich.log", run_dir / "logs" / "train.log"),
    ]
    # latest lightning version that looks like rich training
    ll = repo / "lightning_logs"
    if ll.is_dir():
        versions = sorted(ll.glob("version_*"), key=lambda p: p.stat().st_mtime)
        if versions:
            mapping.append((versions[-1], run_dir / "lightning_logs" / versions[-1].name))

    for src, dst in mapping:
        if not src.exists():
            continue
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

    best = run_dir / "checkpoints" / "medseg_rich.ckpt"
    if best.is_file():
        shutil.copy2(best, run_dir / "checkpoints" / "best.ckpt")
        (run_dir / "BEST_CKPT.txt").write_text(str(best) + "\n", encoding="utf-8")

    pointer = {
        "status": "legacy_archive_while_training_may_still_be_running",
        "live_log": "log_file/train_rich.log",
        "live_ckpt": "save_model/medseg_rich.ckpt",
    }
    (run_dir / "LEGACY_IMPORT.json").write_text(
        json.dumps(pointer, indent=2), encoding="utf-8"
    )
    return run_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive-rich-legacy", action="store_true")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[1]
    for name, info in CONDITIONS.items():
        cdir = ensure_condition_readme(
            name,
            repo_root=repo,
            description=info["description"],
            data_ref=info["data_ref"],
        )
        # convenience links to key artifacts for agent_prompt_eval
        if name == "agent_prompt_eval":
            links = cdir / "artifacts"
            links.mkdir(exist_ok=True)
            for key, rel in info["data_ref"].items():
                src = repo / rel
                if src.exists():
                    _link_or_copy(src, links / Path(rel).name)

        if name in ("rich_prompt", "mask_classic"):
            links = cdir / "data"
            links.mkdir(exist_ok=True)
            for key, rel in info["data_ref"].items():
                if not key.endswith("csv"):
                    continue
                src = (repo / rel).resolve()
                if src.exists():
                    _link_or_copy(src, links / src.name)

        print(f"[ok] condition `{name}` -> {cdir}")

    if args.archive_rich_legacy:
        run = archive_rich_legacy(repo)
        print(f"[ok] archived rich legacy run -> {run}")

    update_registry(repo)
    print("[ok] wrote experiments/REGISTRY.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
