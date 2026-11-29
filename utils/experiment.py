"""Experiment runs: condition folders, informative names, frozen code snapshots.

Layout::

  experiments/
    REGISTRY.json / REGISTRY.md
    conditions/
      <condition>/                 # e.g. rich_prompt, baseline_qata
        README.md
        data_ref.json              # csv / prompt lineage
        runs/
          20261130_041512_rich_prompt_bs16_lr3e-04/
            meta.json
            config.yaml
            code_version.json      # git rev + dirty flag
            code_snapshot/         # frozen copies of train/eval/engine/utils/...
            git_diff.patch         # uncommitted diff at launch (if any)
            checkpoints/
            lightning_logs/
            logs/train.log
            eval/
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


# Source files/dirs frozen into each run for rollback.
DEFAULT_SNAPSHOT_PATHS: Sequence[str] = (
    "train.py",
    "evaluate.py",
    "eval_agent_langguide.py",
    "eval_prompt_variants.py",
    "engine",
    "utils",
    "config",
    "agent_prompt",
    "scripts/generate_training_prompts.py",
    "scripts/export_prompt_csv_for_training.py",
)


def _slug(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text).strip())
    s = re.sub(r"_+", "_", s).strip("_")
    return (s or "exp")[:max_len]


def _fmt_lr(lr: Any) -> str:
    try:
        v = float(lr)
        return f"{v:.0e}" if v < 1e-2 else f"{v:g}"
    except Exception:
        return _slug(lr, 12)


def conditions_root(repo_root: Optional[Path] = None) -> Path:
    root = Path(repo_root) if repo_root else Path.cwd()
    return root / "experiments" / "conditions"


def condition_dir(condition: str, repo_root: Optional[Path] = None) -> Path:
    return conditions_root(repo_root) / _slug(condition, 64)


def runs_root_for_condition(condition: str, repo_root: Optional[Path] = None) -> Path:
    return condition_dir(condition, repo_root) / "runs"


def build_run_name(
    experiment_name: str,
    *,
    batch_size: Any = None,
    lr: Any = None,
    extra: Optional[str] = None,
    timestamp: Optional[str] = None,
) -> str:
    """e.g. 20261130_035942_rich_prompt_bs16_lr3e-04"""
    ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    parts = [ts, _slug(experiment_name)]
    if batch_size is not None:
        parts.append(f"bs{batch_size}")
    if lr is not None:
        parts.append(f"lr{_fmt_lr(lr)}")
    if extra:
        parts.append(_slug(extra, 24))
    return "_".join(parts)


def _git(cmd: List[str], cwd: Path) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", *cmd], cwd=str(cwd), stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return None


def snapshot_code(
    run_dir: Path,
    *,
    repo_root: Optional[Path] = None,
    paths: Sequence[str] = DEFAULT_SNAPSHOT_PATHS,
) -> Dict[str, Any]:
    """Copy key sources + record git identity for this attempt."""
    root = Path(repo_root) if repo_root else Path.cwd()
    snap = run_dir / "code_snapshot"
    snap.mkdir(parents=True, exist_ok=True)

    copied: List[str] = []
    missing: List[str] = []
    for rel in paths:
        src = root / rel
        if not src.exists():
            missing.append(rel)
            continue
        dst = snap / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(
                src,
                dst,
                ignore=shutil.ignore_patterns(
                    "__pycache__", "*.pyc", ".pytest_cache", "runs", "*.ckpt"
                ),
            )
        else:
            shutil.copy2(src, dst)
        copied.append(rel)

    head = _git(["rev-parse", "HEAD"], root)
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], root)
    status = _git(["status", "--porcelain"], root) or ""
    dirty = bool(status.strip())
    diff = _git(["diff", "HEAD"], root) or ""
    # also untracked names only (not full content)
    untracked = _git(["ls-files", "--others", "--exclude-standard"], root) or ""

    if diff:
        (run_dir / "git_diff.patch").write_text(diff, encoding="utf-8")
    if status:
        (run_dir / "git_status.txt").write_text(status + "\n", encoding="utf-8")

    version = {
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "git_head": head,
        "git_branch": branch,
        "git_dirty": dirty,
        "snapshot_paths": copied,
        "missing_paths": missing,
        "untracked_files": [u for u in untracked.splitlines() if u][:200],
        "diff_patch": "git_diff.patch" if diff else None,
        "note": (
            "Restore by copying code_snapshot/* back to repo root, "
            "or checkout git_head and apply git_diff.patch if dirty."
        ),
    }
    (run_dir / "code_version.json").write_text(
        json.dumps(version, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if head:
        (run_dir / "GIT_HEAD.txt").write_text(head + "\n", encoding="utf-8")
    return version


def ensure_condition_readme(
    condition: str,
    *,
    repo_root: Optional[Path] = None,
    description: Optional[str] = None,
    data_ref: Optional[Dict[str, Any]] = None,
) -> Path:
    cdir = condition_dir(condition, repo_root)
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "runs").mkdir(parents=True, exist_ok=True)

    readme = cdir / "README.md"
    if not readme.exists():
        desc = description or f"Experiment condition: `{condition}`."
        readme.write_text(
            f"# Condition: `{condition}`\n\n{desc}\n\n"
            f"Runs live in `runs/`.\n"
            f"Each run freezes code under `code_snapshot/` + `code_version.json`.\n",
            encoding="utf-8",
        )

    if data_ref is not None:
        (cdir / "data_ref.json").write_text(
            json.dumps(data_ref, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    elif not (cdir / "data_ref.json").exists():
        (cdir / "data_ref.json").write_text("{}\n", encoding="utf-8")
    return cdir


def create_run_dir(
    experiment_name: str,
    *,
    condition: Optional[str] = None,
    batch_size: Any = None,
    lr: Any = None,
    extra: Optional[str] = None,
    config_src: Optional[str] = None,
    meta: Optional[Dict[str, Any]] = None,
    repo_root: Optional[Path] = None,
    snapshot: bool = True,
    data_ref: Optional[Dict[str, Any]] = None,
    description: Optional[str] = None,
    runs_root: Optional[str] = None,
) -> Path:
    """Create condition-scoped run dir, snapshot code, update registry.

    ``runs_root`` if provided overrides the default
    ``experiments/conditions/<condition>/runs``.
    """
    root = Path(repo_root) if repo_root else Path.cwd()
    cond = _slug(condition or experiment_name, 64)
    ensure_condition_readme(
        cond, repo_root=root, description=description, data_ref=data_ref
    )

    if runs_root:
        base = Path(runs_root)
    else:
        base = runs_root_for_condition(cond, root)
    base.mkdir(parents=True, exist_ok=True)

    name = build_run_name(
        experiment_name, batch_size=batch_size, lr=lr, extra=extra
    )
    run_dir = base / name
    if run_dir.exists():
        i = 2
        while (base / f"{name}_{i}").exists():
            i += 1
        run_dir = base / f"{name}_{i}"

    for sub in ("checkpoints", "lightning_logs", "logs", "eval", "eval/vis"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    if config_src and Path(config_src).is_file():
        shutil.copy2(config_src, run_dir / "config.yaml")

    version = None
    if snapshot:
        version = snapshot_code(run_dir, repo_root=root)

    payload = {
        "run_name": run_dir.name,
        "condition": cond,
        "experiment_name": experiment_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "batch_size": batch_size,
        "lr": lr,
        "cwd": str(root),
        "run_dir": str(run_dir),
        "code_head": (version or {}).get("git_head"),
        "code_dirty": (version or {}).get("git_dirty"),
    }
    if meta:
        payload.update(meta)
    (run_dir / "meta.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    update_registry(root)
    return run_dir


def resolve_experiment_name(args, config_path: str) -> str:
    name = getattr(args, "experiment_name", None)
    if name:
        return str(name)
    return Path(config_path).stem


def resolve_condition(args, experiment_name: str) -> str:
    cond = getattr(args, "experiment_condition", None) or getattr(
        args, "condition", None
    )
    return str(cond or experiment_name)


def iter_runs(repo_root: Optional[Path] = None) -> List[Dict[str, Any]]:
    root = Path(repo_root) if repo_root else Path.cwd()
    rows: List[Dict[str, Any]] = []
    base = conditions_root(root)
    if not base.exists():
        return rows
    for cdir in sorted(base.iterdir()):
        if not cdir.is_dir():
            continue
        runs = cdir / "runs"
        if not runs.is_dir():
            continue
        for rdir in sorted(runs.iterdir()):
            if not rdir.is_dir():
                continue
            meta_path = rdir / "meta.json"
            meta: Dict[str, Any] = {}
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            summary = {}
            for cand in ("train_summary.json", "eval/metrics.json"):
                p = rdir / cand
                if p.is_file():
                    try:
                        summary[cand] = json.loads(p.read_text(encoding="utf-8"))
                    except Exception:
                        pass
            rows.append(
                {
                    "condition": cdir.name,
                    "run_name": rdir.name,
                    "run_dir": str(rdir),
                    "meta": meta,
                    "has_checkpoint": any((rdir / "checkpoints").glob("*.ckpt")),
                    "has_code_snapshot": (rdir / "code_snapshot").is_dir(),
                    "summaries": summary,
                }
            )
    return rows


def update_registry(repo_root: Optional[Path] = None) -> Path:
    """Rewrite experiments/REGISTRY.json and REGISTRY.md."""
    root = Path(repo_root) if repo_root else Path.cwd()
    exp = root / "experiments"
    exp.mkdir(parents=True, exist_ok=True)
    rows = iter_runs(root)
    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "n_runs": len(rows),
        "conditions": sorted({r["condition"] for r in rows}),
        "runs": rows,
    }
    json_path = exp / "REGISTRY.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Experiment Registry",
        "",
        f"Updated: {payload['updated_at']}  ",
        f"Runs: **{payload['n_runs']}**  ",
        f"Conditions: {', '.join(f'`{c}`' for c in payload['conditions']) or '(none)'}",
        "",
        "| condition | run | ckpt | code snapshot | path |",
        "|-----------|-----|:----:|:-------------:|------|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['condition']}` | `{r['run_name']}` | "
            f"{'yes' if r['has_checkpoint'] else ''} | "
            f"{'yes' if r['has_code_snapshot'] else ''} | "
            f"`{r['run_dir']}` |"
        )
    lines.append("")
    md_path = exp / "REGISTRY.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path
